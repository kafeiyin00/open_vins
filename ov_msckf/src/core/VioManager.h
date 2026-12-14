/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef OV_MSCKF_VIOMANAGER_H
#define OV_MSCKF_VIOMANAGER_H

#include <Eigen/StdVector>
#include <algorithm>
#include <atomic>
#include <boost/filesystem.hpp>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "VioManagerOptions.h"
#include "feat/Feature.h"

namespace ov_core {
struct ImuData;
struct CameraData;
class TrackBase;
class FeatureInitializer;
} // namespace ov_core
namespace ov_init {
class InertialInitializer;
} // namespace ov_init
namespace ov_type {
class Landmark;
} // namespace ov_type

namespace ov_msckf {

class State;
class StateHelper;
class UpdaterMSCKF;
class UpdaterSLAM;
class UpdaterZeroVelocity;
class Propagator;

/**
 * @brief Core class that manages the entire system
 *
 * This class contains the state and other algorithms needed for the MSCKF to work.
 * We feed in measurements into this class and send them to their respective algorithms.
 * If we have measurements to propagate or update with, this class will call on our state to do that.
 */
class VioManager {

public:
  /**
   * @brief Default constructor, will load all configuration variables
   * @param params_ Parameters loaded from either ROS or CMDLINE
   */
  VioManager(VioManagerOptions &params_);

  /**
   * @brief Feed function for inertial data
   * @param message Contains our timestamp and inertial information
   */
  void feed_measurement_imu(const ov_core::ImuData &message);

  /**
   * @brief Feed function for camera measurements
   * @param message Contains our timestamp, images, and camera ids
   */
  void feed_measurement_camera(const ov_core::CameraData &message) { track_image_and_update(message); }

  /**
   * @brief Feed function for a synchronized simulated cameras
   * @param timestamp Time that this image was collected
   * @param camids Camera ids that we have simulated measurements for
   * @param feats Raw uv simulated measurements
   */
  void feed_measurement_simulation(double timestamp, const std::vector<int> &camids,
                                   const std::vector<std::vector<std::pair<size_t, Eigen::VectorXf>>> &feats);

  /**
   * @brief Given a state, this will initialize our IMU state.
   * @param imustate State in the MSCKF ordering: [time(sec),q_GtoI,p_IinG,v_IinG,b_gyro,b_accel]
   */
  void initialize_with_gt(Eigen::Matrix<double, 17, 1> imustate);

  /// If we are initialized or not. A zero velocity update counts as an update: a still start (static init, ZUPT on)
  /// only does ZUPTs until it moves, with no clones to run the MSCKF update on, and the estimate (gravity aligned, at
  /// rest at the origin) is valid all along -- without this nothing is published until the platform moves.
  bool initialized() { return is_initialized_vio && (timelastupdate != -1 || zupt_since_init); }

  /// Timestamp that the system was initialized at
  double initialized_time() { return startup_time; }

  /// Accessor for current system parameters
  VioManagerOptions get_params() { return params; }

  /// Accessor to get the current state
  std::shared_ptr<State> get_state() { return state; }

  /// Accessor to get the current propagator
  std::shared_ptr<Propagator> get_propagator() { return propagator; }

  /// Get a nice visualization image of what tracks we have
  cv::Mat get_historical_viz_image();

  /// Returns 3d SLAM features in the global frame
  std::vector<Eigen::Vector3d> get_features_SLAM();

  /// Returns 3d ARUCO features in the global frame
  std::vector<Eigen::Vector3d> get_features_ARUCO();

  /// Returns 3d features used in the last update in global frame
  std::vector<Eigen::Vector3d> get_good_features_MSCKF() { return good_features_MSCKF; }

  /**
   * @brief A triangulated feature with the bookkeeping a downstream consumer
   * (e.g. a learned safe-corridor predictor) wants alongside the 3D point.
   */
  struct FeatToken {
    size_t id = 0;
    Eigen::Vector3d p_FinG = Eigen::Vector3d::Zero();
    float track_len = -1;   ///< seconds between first and last observation
    int n_obs = -1;         ///< total observations over all cameras
    int cams = 0;           ///< bitmask of camera ids that observed it
    double first_t = -1;    ///< first observation time
    int kind = 0;           ///< 0 = SLAM (in state), 1 = MSCKF (used in the last update)
  };

  /// MSCKF features used in the last update, with track statistics
  std::vector<FeatToken> get_good_feature_tokens_MSCKF() { return good_feature_tokens_MSCKF; }

  /// SLAM features currently in the state, in the global frame, with track statistics
  std::vector<FeatToken> get_feature_tokens_SLAM();

  /// Fill the track statistics of a token from a tracked feature
  static void fill_token_stats(FeatToken &tok, const std::shared_ptr<ov_core::Feature> &feat);

  /// Return the image used when projecting the active tracks
  /// Whether anything reads get_active_tracks() / get_active_image(): the visualizer's loop-closure topics, set by it
  /// on every frame from their subscribers. Without a reader the per-frame re-triangulation of every active track and
  /// the track image are skipped (most of the 14 ms "re-tri & marg" a frame on the board, 2026-11-14).
  /// OV_ACTIVE_TRACKS=1 computes them always, 0 never.
  void set_active_tracks_wanted(bool wanted) { active_tracks_wanted = wanted; }

  void get_active_image(double &timestamp, cv::Mat &image) {
    timestamp = active_tracks_time;
    image = active_image;
  }

  /// Returns active tracked features in the current frame
  void get_active_tracks(double &timestamp, std::unordered_map<size_t, Eigen::Vector3d> &feat_posinG,
                         std::unordered_map<size_t, Eigen::Vector3d> &feat_tracks_uvd) {
    timestamp = active_tracks_time;
    feat_posinG = active_tracks_posinG;
    feat_tracks_uvd = active_tracks_uvd;
  }

protected:
  /**
   * @brief Given a new set of camera images, this will track them.
   *
   * If we are having stereo tracking, we should call stereo tracking functions.
   * Otherwise we will try to track on each of the images passed.
   *
   * @param message Contains our timestamp, images, and camera ids
   */
  void track_image_and_update(const ov_core::CameraData &message);

  /**
   * @brief This will do the propagation and feature updates to the state
   * @param message Contains our timestamp, images, and camera ids
   */
  void do_feature_propagate_update(const ov_core::CameraData &message);

  /**
   * @brief Landmarks from the features two cameras see at once, while a zero velocity update holds the state.
   *
   * A zero velocity update returns before any visual update: no clone, no triangulation, so a still start has no
   * 3d point until the first motion, and nothing but the IMU to hold on to at that moment. Features with
   * observations in two cameras of the rig do not need motion: the cameras' baseline gives their depth. This
   * clones the (still) pose at the current time, at most every zupt_stereo_period seconds and only when there are
   * such features that are not landmarks yet, and hands them to the SLAM updater's delayed initialization (the
   * same triangulation, chi2 test and covariance as for any other landmark). The clone window is kept as the
   * main update keeps it. A feature that fails stays marked as used and is not tried again while standing.
   */
  void zupt_init_stereo_landmarks(const ov_core::CameraData &message);

  /// A landmark of the state in the global frame (as get_features_SLAM() does for all of them)
  Eigen::Vector3d landmark_in_global(const std::shared_ptr<ov_type::Landmark> &landmark);

  /**
   * @brief This function will try to initialize the state.
   *
   * This should call on our initializer and try to init the state.
   * In the future we should call the structure-from-motion code from here.
   * This function could also be repurposed to re-initialize the system after failure.
   *
   * @param message Contains our timestamp, images, and camera ids
   * @return True if we have successfully initialized
   */
  bool try_to_initialize(const ov_core::CameraData &message);

  /**
   * @brief This function will will re-triangulate all features in the current frame
   *
   * For all features that are currently being tracked by the system, this will re-triangulate them.
   * This is useful for downstream applications which need the current pointcloud of points (e.g. loop closure).
   * This will try to triangulate *all* points, not just ones that have been used in the update.
   *
   * @param message Contains our timestamp, images, and camera ids
   */
  void retriangulate_active_tracks(const ov_core::CameraData &message);

  /// Manager parameters
  VioManagerOptions params;

  /// Our master state object :D
  std::shared_ptr<State> state;

  /// Propagator of our state
  std::shared_ptr<Propagator> propagator;

  /// Our sparse feature tracker (klt or descriptor)
  std::shared_ptr<ov_core::TrackBase> trackFEATS;

  /// Our aruoc tracker
  std::shared_ptr<ov_core::TrackBase> trackARUCO;

  /// State initializer
  std::shared_ptr<ov_init::InertialInitializer> initializer;

  /// Boolean if we are initialized or not
  bool is_initialized_vio = false;

  /// Our MSCKF feature updater
  std::shared_ptr<UpdaterMSCKF> updaterMSCKF;

  /// Our SLAM/ARUCO feature updater
  std::shared_ptr<UpdaterSLAM> updaterSLAM;

  /// Our zero velocity tracker
  std::shared_ptr<UpdaterZeroVelocity> updaterZUPT;

  /// This is the queue of measurement times that have come in since we starting doing initialization
  /// After we initialize, we will want to prop & update to the latest timestamp quickly
  std::vector<double> camera_queue_init;
  std::mutex camera_queue_init_mtx;

  // Timing statistic file and variables
  std::ofstream of_statistics;
  boost::posix_time::ptime rT1, rT2, rT3, rT4, rT5, rT6, rT7;

  // Track how much distance we have traveled
  double timelastupdate = -1;
  double distance = 0;

  // Startup time of the filter
  double startup_time = -1;

  // Threads and their atomics
  std::atomic<bool> thread_init_running, thread_init_success;

  // If we did a zero velocity update
  bool did_zupt_update = false;
  bool has_moved_since_zupt = false;
  bool zupt_since_init = false; // a ZUPT has updated the state since initialization (see initialized())

  /// If a zero-velocity update may run on the frame at cam_time: never over shock samples; as configured
  /// (zupt_only_at_beginning), or re-armed after a shock (shock_rearm_zupt)
  bool zupt_allowed(double cam_time);
  double shock_zupt_logged = -1; // last shock whose re-armed ZUPT was logged

  // zupt_init_stereo_landmarks(): when the standstill began and the last attempt; what it initialized (id ->
  // position then), to say after the first motion how many of them held and how far they moved
  double zupt_stereo_first = -1, zupt_stereo_last = -1, zupt_stereo_moved = -1;
  const double zupt_stereo_period = 0.5;
  std::map<size_t, Eigen::Vector3d> zupt_stereo_init_pos;

  // Good features that where used in the last update (used in visualization)
  std::vector<Eigen::Vector3d> good_features_MSCKF;

  /// Same features, with the bookkeeping of FeatToken
  std::vector<FeatToken> good_feature_tokens_MSCKF;

  // Re-triangulated features 3d positions seen from the current frame (used in visualization)
  // For each feature we have a linear system A * p_FinG = b we create and increment their costs
  std::atomic<bool> active_tracks_wanted{true};
  double active_tracks_time = -1;
  std::unordered_map<size_t, Eigen::Vector3d> active_tracks_posinG;
  std::unordered_map<size_t, Eigen::Vector3d> active_tracks_uvd;
  cv::Mat active_image;
  std::map<size_t, Eigen::Matrix3d> active_feat_linsys_A;
  std::map<size_t, Eigen::Vector3d> active_feat_linsys_b;
  std::map<size_t, int> active_feat_linsys_count;
};

} // namespace ov_msckf

#endif // OV_MSCKF_VIOMANAGER_H
