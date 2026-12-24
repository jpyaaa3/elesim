#include "control.h"
#include "correction_model.h"
#include "current_trace.h"
#include "motion_limits.h"

#include "dynamixel_sdk/dynamixel_sdk.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <time.h>

namespace {

constexpr std::array<uint8_t, 5> kIds{1, 2, 3, 4, 5};
constexpr uint16_t kTorqueEnable = 64;
constexpr uint16_t kOperatingMode = 11;
constexpr uint16_t kProfileAcceleration = 108;
constexpr uint16_t kProfileVelocity = 112;
constexpr uint16_t kGoalPosition = 116;
constexpr uint16_t kPresentCurrent = 126;
constexpr uint16_t kPresentLoad = 126;
constexpr uint16_t kPresentPosition = 132;
constexpr int kTickMax = 4095;
constexpr double kCurrentUnitMa = 2.69;
constexpr auto kControlPeriod = std::chrono::milliseconds(5);

double monotonic_seconds() {
  timespec value{};
  if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
    throw std::runtime_error("CLOCK_MONOTONIC unavailable");
  }
  return static_cast<double>(value.tv_sec) +
         static_cast<double>(value.tv_nsec) / 1e9;
}

void copy_error(const std::string& message, char* output, size_t size) {
  if (output == nullptr || size == 0) return;
  const size_t count = std::min(message.size(), size - 1);
  std::memcpy(output, message.data(), count);
  output[count] = '\0';
}

double clamp(double value, double low, double high) {
  return std::min(std::max(value, low), high);
}

void validate_config(const ElesimArmConfig& cfg) {
  if (cfg.baudrate <= 0 || cfg.current_limit_ma <= 0 ||
      cfg.claw_contact_load_permille <= 0 ||
      cfg.claw_contact_load_permille > 1000 ||
      cfg.claw_stall_position_ticks <= 0 ||
      cfg.read_failure_limit <= 0 || !std::isfinite(cfg.monitor_period_s) ||
      cfg.monitor_period_s < 0.0 || !std::isfinite(cfg.linear_motor_limit_deg) ||
      cfg.linear_motor_limit_deg <= 0.0 ||
      !std::isfinite(cfg.claw_contact_stall_s) || cfg.claw_contact_stall_s <= 0.0) {
    throw std::invalid_argument("invalid arm configuration");
  }
  for (int i = 0; i < 4; ++i) {
    if ((cfg.motor_direction[i] != 1 && cfg.motor_direction[i] != -1) ||
        !std::isfinite(cfg.q_min[i]) || !std::isfinite(cfg.q_max[i]) ||
        !std::isfinite(cfg.motor_min_deg[i]) ||
        !std::isfinite(cfg.motor_max_deg[i]) ||
        !std::isfinite(cfg.max_motor_velocity_deg_s[i]) ||
        cfg.max_motor_velocity_deg_s[i] <= 0.0 ||
        cfg.q_min[i] >= cfg.q_max[i] ||
        cfg.motor_min_deg[i] >= cfg.motor_max_deg[i]) {
      throw std::invalid_argument("invalid arm axis mapping");
    }
  }
  for (int i = 0; i < 5; ++i) {
    if (cfg.profile_velocity[i] <= 0 || cfg.profile_acceleration[i] <= 0) {
      throw std::invalid_argument("invalid arm motor profile");
    }
  }
}

std::array<double, 4> map_q(const ElesimArmConfig& cfg,
                            const std::array<double, 4>& q) {
  std::array<double, 4> degrees{};
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(q[i]) || q[i] < cfg.q_min[i] || q[i] > cfg.q_max[i]) {
      throw std::invalid_argument("q_out_of_bounds");
    }
    const double t = i == 0
                         ? (cfg.q_max[i] - q[i]) /
                               (cfg.q_max[i] - cfg.q_min[i])
                         : (q[i] - cfg.q_min[i]) /
                               (cfg.q_max[i] - cfg.q_min[i]);
    degrees[i] = cfg.motor_min_deg[i] +
                 t * (cfg.motor_max_deg[i] - cfg.motor_min_deg[i]);
  }
  return degrees;
}

int tick_for_degrees(double degrees, int direction, double low, double high) {
  if (!std::isfinite(degrees)) throw std::invalid_argument("nonfinite motor goal");
  const double limited = clamp(clamp(degrees, low, high), 0.0, 360.0);
  // Match the former Python driver's round-to-even tick conversion.
  int tick = static_cast<int>(std::nearbyint(
      limited * (static_cast<double>(kTickMax) / 360.0)));
  tick = std::clamp(tick, 0, kTickMax);
  return direction < 0 ? kTickMax - tick : tick;
}

class ArmController {
 public:
  ArmController(std::string device, const ElesimArmConfig& config)
      : device_(std::move(device)),
        config_(config),
        port_(dynamixel::PortHandler::getPortHandler(device_.c_str())),
        packet_(dynamixel::PacketHandler::getPacketHandler(2.0)),
        writer_(port_.get(), packet_, kGoalPosition, 4),
        reader_(port_.get(), packet_, kPresentPosition, 4) {
    validate_config(config_);
    elesim_arm::constrain_arm_profiles(config_.profile_velocity, config_.max_motor_velocity_deg_s);
    if (device_.empty() || !port_ || !packet_) {
      throw std::invalid_argument("Dynamixel device is unavailable");
    }
  }

  ~ArmController() {
    try {
      close();
    } catch (...) {
    }
  }

  void set_claw_enabled(bool enabled) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) throw std::runtime_error("claw configuration requires a closed bus");
    ids_.assign(kIds.begin(), kIds.begin() + (enabled ? 5 : 4));
  }

  void set_roll_current_limit_ma(int32_t limit) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) throw std::runtime_error("Roll current configuration requires a closed bus");
    if (limit <= 0) throw std::invalid_argument("Roll current limit must be positive");
    roll_current_limit_ma_ = limit;
  }

  void measure_home_once() {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    require_healthy();
    if (torque_enabled_ || ever_enabled_ || probe_requested_ || roll_current_limit_ma_ ||
        config_.current_limit_ma != 2500 || config_.monitor_period_s > .05)
      throw std::runtime_error("Home measurement requires a fresh standard demo controller");
    probe_requested_ = true;
  }

  void open() {
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) return;
    if (!port_->openPort() || !port_->setBaudRate(config_.baudrate)) {
      port_->closePort();
      throw std::runtime_error("failed to open Dynamixel bus at configured baudrate");
    }
    reader_.clearParam();
    for (uint8_t id : ids_) {
      if (!reader_.addParam(id)) {
        port_->closePort();
        throw std::runtime_error("failed to configure Dynamixel position read");
      }
    }
    opened_ = true;
    stop_monitor_ = false;
    monitor_ = std::thread([this] { monitor_loop(); });
  }

  void close() {
    stop_monitor_ = true;
    if (monitor_.joinable()) monitor_.join();
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) {
      port_->closePort();
      opened_ = false;
    }
  }

  void command_q(const double* raw, bool manual = false) {
    if (raw == nullptr) throw std::invalid_argument("missing q");
    std::array<double, 4> theoretical{};
    std::copy(raw, raw + 4, theoretical.begin());
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    require_healthy();
    // Only the first manual target of the first torque session can qualify.
    // The wire carries the joint goal, not the name of the button.
    const bool probe = probe_pending_ && manual && torque_enabled_ &&
                       std::abs(theoretical[0] + .12) < 1e-7 &&
                       std::abs(theoretical[1]) < 1e-7 &&
                       std::abs(theoretical[2] + .593411945678072) < 1e-7 &&
                       std::abs(theoretical[3] - .593411945678072) < 1e-7;
    cancel_probe();
    const auto corrected =
        elesim_arm::correct_q(theoretical, current_imu_locked(), model_);
    const auto degrees = map_q(config_, corrected);
    if (manual) {
      if (!torque_enabled_) throw std::runtime_error("arm torque is off");
      verify_manual_profile();
      // The servo owns the entire move. Never let an older streamed goal
      // overwrite this write or use the endpoint as a measured start.
      theoretical_q_.reset();
      commanded_degrees_.reset();
      write_arm_degrees(degrees);
      if (probe) {
        probe_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        current_trace_.home();
      }
      return;
    }
    if (torque_enabled_ && !commanded_degrees_) {
      // Cancel the servo's outstanding final goal even if the first
      // automatic sample exactly matches the measured position.
      const auto start = measured_degrees();
      write_arm_degrees(start);
      commanded_degrees_ = start;
      last_control_at_ = std::chrono::steady_clock::now();
    }
    theoretical_q_ = theoretical;
  }

  void select_model(const char* id, int32_t version,
                    const ElesimArmProgram* raw_program) {
    if (id == nullptr || raw_program == nullptr || version < 1 || version > 65535) {
      throw std::invalid_argument("invalid IMU model descriptor");
    }
    const std::string name(id);
    if (name.empty() || name.size() > 64 ||
        !std::all_of(name.begin(), name.end(), [](unsigned char value) {
          return (value >= 'a' && value <= 'z') ||
                 (value >= 'A' && value <= 'Z') ||
                 (value >= '0' && value <= '9') || value == '_' ||
                 value == '.' || value == '-';
        })) {
      throw std::invalid_argument("invalid IMU model id");
    }
    elesim_arm::Program candidate{};
    candidate.count = raw_program->count;
    if (candidate.count < 4 || candidate.count > 64) {
      throw std::invalid_argument("invalid IMU model size");
    }
    for (int i = 0; i < candidate.count; ++i) {
      const auto& node = raw_program->nodes[i];
      candidate.nodes[i] = {node.op, node.a, node.b, node.value};
    }
    std::copy(raw_program->outputs, raw_program->outputs + 4,
              candidate.outputs.begin());
    candidate = elesim_arm::compile_program(candidate);
    std::lock_guard<std::mutex> guard(mutex_);
    if (candidate.requires_imu && !current_imu_locked().valid) {
      throw std::runtime_error("IMU sample unavailable for selected model");
    }
    model_ = candidate;
    model_id_ = name;
    model_version_ = version;
    last_corrected_q_.reset();
  }

  void submit_imu(const ElesimImuSample* sample) {
    if (sample == nullptr) throw std::invalid_argument("missing IMU sample");
    if (!std::isfinite(sample->sampled_monotonic_s) ||
        sample->sampled_monotonic_s <= 0.0 ||
        sample->sampled_monotonic_s > monotonic_seconds() + 0.01) {
      throw std::invalid_argument("invalid IMU timestamp");
    }
    for (double value : sample->rpy) {
      if (!std::isfinite(value)) throw std::invalid_argument("invalid IMU sample");
    }
    std::lock_guard<std::mutex> guard(mutex_);
    if (sample->sampled_monotonic_s <= imu_.sampled_monotonic_s) {
      throw std::invalid_argument("stale IMU sample");
    }
    std::copy(sample->rpy, sample->rpy + 3, imu_.rpy.begin());
    imu_.sampled_monotonic_s = sample->sampled_monotonic_s;
    imu_.valid = true;
  }

  void command_claw(double degrees) {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    require_healthy();
    cancel_probe();
    if (ids_.size() != 5) throw std::runtime_error("claw_not_installed");
    const auto tick = tick_for_degrees(degrees, 1, 230.0, 340.0);
    int32_t measured_tick = snapshot_.valid ? snapshot_.ticks[4] : -1;
    if (measured_tick < 0) {
      std::array<int32_t, 5> ticks{};
      read_positions(ticks);
      measured_tick = ticks[4];
    }
    if (claw_contact_hold_) {
      // Pilot may repeat the same close intent in later arm targets. Keep the
      // measured contact point until an explicit opening goal arrives.
      if (tick < claw_contact_hold_tick_ - config_.claw_stall_position_ticks) return;
      if (tick <= claw_contact_hold_tick_ + config_.claw_stall_position_ticks) return;
      claw_contact_hold_ = false;
    }
    if (claw_goal_tick_ && *claw_goal_tick_ == tick) return;
    claw_goal_tick_ = tick;
    claw_closing_ = tick + config_.claw_stall_position_ticks < measured_tick;
    claw_stall_since_.reset();
    write4(kIds[4], kGoalPosition, static_cast<uint32_t>(tick));
  }

  void torque_on() {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    require_healthy();
    try {
      torque_off_locked();
      for (uint8_t id : ids_) write1(id, kOperatingMode, 3);
      for (size_t index = 0; index < ids_.size(); ++index) {
        write4(kIds[index], kProfileVelocity,
               static_cast<uint32_t>(config_.profile_velocity[index]));
        write4(kIds[index], kProfileAcceleration,
               static_cast<uint32_t>(config_.profile_acceleration[index]));
      }
      // Position-mode changes can reset multi-turn encoders. Read afterwards
      // and preload every goal before torque-on so no old goal can cause a jump.
      std::array<int32_t, 5> ticks{};
      read_positions(ticks);
      std::array<double, 4> degrees{};
      for (size_t i = 0; i < ids_.size(); ++i) {
        if (ticks[i] < 0 || ticks[i] > kTickMax)
          throw std::runtime_error("motor position outside single-turn range");
        write4(kIds[i], kGoalPosition, static_cast<uint32_t>(ticks[i]));
        if (i < 4) {
          const int oriented = config_.motor_direction[i] < 0 ? kTickMax - ticks[i] : ticks[i];
          degrees[i] = static_cast<double>(oriented) * 360.0 / kTickMax;
        }
      }
      commanded_degrees_ = degrees;
      last_control_at_ = std::chrono::steady_clock::now();
      for (uint8_t id : ids_) write1(id, kTorqueEnable, 1);
      torque_enabled_ = true;
      probe_pending_ = probe_requested_ && !ever_enabled_;
      ever_enabled_ = true;
    } catch (...) {
      try {
        torque_off_locked();
      } catch (...) {
      }
      throw;
    }
  }

  void torque_off() {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    torque_off_locked();
  }

  void safe_hold() {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    cancel_probe();
    theoretical_q_.reset();
    last_corrected_q_.reset();
    if (!torque_enabled_) return;
    const auto degrees = measured_degrees();
    write_arm_degrees(degrees);
    commanded_degrees_ = degrees;
    last_control_at_ = std::chrono::steady_clock::now();
  }

  std::array<double, 4> measured_degrees() {
    std::array<int32_t, 5> ticks{};
    read_positions(ticks);
    std::array<double, 4> degrees{};
    for (int i = 0; i < 4; ++i) {
      const int tick = std::clamp(ticks[i], 0, kTickMax);
      const int oriented = config_.motor_direction[i] < 0 ? kTickMax - tick : tick;
      degrees[i] = static_cast<double>(oriented) * 360.0 / kTickMax;
    }
    return degrees;
  }

  void clear_fault() {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    if (torque_enabled_) throw std::runtime_error("torque_must_be_off");
    fault_.clear();
    read_failures_ = 0;
    try {
      sample_locked();
      require_healthy();
    } catch (const std::exception& error) {
      fault_ = error.what();
      throw;
    }
  }

  int reboot_faulted_motor() {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    if (torque_enabled_) throw std::runtime_error("torque_must_be_off");
    constexpr char kHardwareError[] = "[RxPacketError] Hardware error occurred.";
    if (fault_.find(kHardwareError) == std::string::npos) {
      throw std::runtime_error("no_rebootable_dynamixel_hardware_error");
    }

    int motor_id = 0;
    for (uint8_t id : ids_) {
      const std::string marker = "Dynamixel ID " + std::to_string(id) + ":";
      if (fault_.find(marker) == std::string::npos) continue;
      if (motor_id != 0 && motor_id != id) {
        throw std::runtime_error("multiple_hardware_error_motors; reboot individually");
      }
      motor_id = id;
    }
    if (motor_id == 0) {
      throw std::runtime_error("hardware_error_motor_id_unavailable");
    }

    // The software flag is not proof that every actuator actually accepted
    // the earlier torque-off writes. Read the hardware registers before the
    // reboot, and fail closed if any motor is still energized or unreadable.
    for (uint8_t id : ids_) {
      uint8_t torque = 1;
      uint8_t error = 0;
      const int result = packet_->read1ByteTxRx(port_.get(), id, kTorqueEnable,
                                                &torque, &error);
      check_result_allow_hardware_alert(result, error, id);
      if (torque != 0) {
        throw std::runtime_error("torque_not_off_before_reboot_for_id_" +
                                 std::to_string(id));
      }
    }

    // A shutdown reboot may restore Torque Enable. Before reboot, replace the
    // possibly stale goal with the latest measured position. This is only
    // attempted while torque is off and the hardware error is latched.
    std::array<int32_t, 5> ticks{};
    read_positions(ticks);
    const int32_t present_tick = ticks[static_cast<size_t>(motor_id - 1)];
    if (present_tick < 0 || present_tick > kTickMax) {
      throw std::runtime_error("faulted_motor_position_unavailable");
    }
    write4_allow_hardware_alert(motor_id, kGoalPosition,
                                static_cast<uint32_t>(present_tick));
    uint32_t preloaded_goal = 0;
    uint8_t goal_error = 0;
    const int goal_result = packet_->read4ByteTxRx(
        port_.get(), motor_id, kGoalPosition, &preloaded_goal, &goal_error);
    check_result_allow_hardware_alert(goal_result, goal_error, motor_id);
    if (preloaded_goal != static_cast<uint32_t>(present_tick)) {
      throw std::runtime_error("faulted_motor_goal_preload_verification_failed");
    }

    uint8_t reboot_error = 0;
    const int reboot_result = packet_->reboot(port_.get(), motor_id, &reboot_error);
    check_result_allow_hardware_alert(reboot_result, reboot_error, motor_id);

    // The response can arrive just before the servo restarts. Wait for the
    // exact motor to answer again, then disable torque before clearing the
    // software latch. The operator UI also requires a physical-support ack.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    bool online = false;
    while (std::chrono::steady_clock::now() < deadline) {
      uint16_t model_number = 0;
      uint8_t ping_error = 0;
      const int result = packet_->ping(port_.get(), motor_id, &model_number, &ping_error);
      if (result == COMM_SUCCESS && (ping_error & 0x7f) == 0) {
        online = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (!online) throw std::runtime_error("faulted_motor_did_not_return_after_reboot");

    // Shutdown recovery can re-enable the actuator. Force all configured actuators
    // off, then read the register back before reporting recovery complete.
    for (uint8_t id : ids_) write1_allow_hardware_alert(id, kTorqueEnable, 0);
    for (uint8_t id : ids_) {
      uint8_t torque = 1;
      uint8_t error = 0;
      const int result = packet_->read1ByteTxRx(port_.get(), id, kTorqueEnable,
                                                &torque, &error);
      check_result_allow_hardware_alert(result, error, id);
      if (torque != 0) {
        throw std::runtime_error("torque_off_verification_failed_for_id_" +
                                 std::to_string(id));
      }
    }

    torque_enabled_ = false;
    theoretical_q_.reset();
    last_corrected_q_.reset();
    commanded_degrees_.reset();
    fault_.clear();
    read_failures_ = 0;
    try {
      sample_locked();
    } catch (const std::exception& error) {
      fault_ = error.what();
      throw;
    }
    if (!fault_.empty()) throw std::runtime_error(fault_);
    std::cerr << "[robot-arm] rebooted Dynamixel ID " << motor_id
              << "; torque verified OFF on all motors" << std::endl;
    return motor_id;
  }

  ElesimArmSnapshot snapshot(std::string& fault) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto result = snapshot_;
    result.torque_enabled = torque_enabled_ ? 1 : 0;
    result.read_failures = read_failures_;
    copy_error(model_id_, result.model_id, sizeof(result.model_id));
    result.model_version = model_version_;
    result.imu_valid = current_imu_locked().valid ? 1 : 0;
    fault = fault_;
    return result;
  }

 private:
  elesim_arm::ImuSample current_imu_locked() const {
    auto sample = imu_;
    sample.valid = sample.valid &&
                   monotonic_seconds() - sample.sampled_monotonic_s <= 0.1;
    return sample;
  }

  void require_open() const {
    if (!opened_) throw std::runtime_error("Dynamixel bus is closed");
  }

  void require_healthy() const {
    if (!fault_.empty()) throw std::runtime_error("arm safety fault: " + fault_);
  }

  void check_result(int result, uint8_t error, uint8_t id) const {
    if (result != COMM_SUCCESS) {
      throw std::runtime_error("Dynamixel ID " + std::to_string(id) + ": " +
                               packet_->getTxRxResult(result));
    }
    if (error != 0) {
      throw std::runtime_error("Dynamixel ID " + std::to_string(id) + ": " +
                               packet_->getRxPacketError(error));
    }
  }

  void check_result_allow_hardware_alert(int result, uint8_t error,
                                         uint8_t id) const {
    if (result != COMM_SUCCESS) {
      throw std::runtime_error("Dynamixel ID " + std::to_string(id) + ": " +
                               packet_->getTxRxResult(result));
    }
    // Protocol 2.0 reserves bit 7 for the hardware-alert flag. During recovery
    // it may still be present in the reply to the command that clears it.
    if ((error & 0x7f) != 0) {
      throw std::runtime_error("Dynamixel ID " + std::to_string(id) + ": " +
                               packet_->getRxPacketError(error));
    }
  }

  void write1_allow_hardware_alert(uint8_t id, uint16_t address, uint8_t value) {
    uint8_t error = 0;
    const int result = packet_->write1ByteTxRx(port_.get(), id, address, value, &error);
    check_result_allow_hardware_alert(result, error, id);
  }

  void write4_allow_hardware_alert(uint8_t id, uint16_t address, uint32_t value) {
    uint8_t error = 0;
    const int result = packet_->write4ByteTxRx(port_.get(), id, address, value, &error);
    check_result_allow_hardware_alert(result, error, id);
  }

  void write1(uint8_t id, uint16_t address, uint8_t value) {
    uint8_t error = 0;
    const int result = packet_->write1ByteTxRx(port_.get(), id, address, value, &error);
    check_result(result, error, id);
  }

  void write4(uint8_t id, uint16_t address, uint32_t value) {
    uint8_t error = 0;
    const int result = packet_->write4ByteTxRx(port_.get(), id, address, value, &error);
    check_result(result, error, id);
  }

  void verify_manual_profile() {
    if (manual_profile_verified_) return;
    // Drive Mode bit 2 changes the velocity register to a duration in ms.
    // Check once per torque cycle before delegating motion to the servos.
    constexpr uint16_t drive_mode = 10;
    for (int i = 0; i < 4; ++i) {
      uint8_t mode = 0, error = 0;
      uint32_t velocity = 0;
      int result = packet_->read1ByteTxRx(port_.get(), kIds[i], drive_mode, &mode, &error);
      check_result(result, error, kIds[i]);
      result = packet_->read4ByteTxRx(port_.get(), kIds[i], kProfileVelocity, &velocity, &error);
      check_result(result, error, kIds[i]);
      if ((mode & 4) || !velocity || velocity != static_cast<uint32_t>(config_.profile_velocity[i]) ||
          velocity * (0.229 * 6.0) > config_.max_motor_velocity_deg_s[i]) {
        throw std::runtime_error("manual arm needs a bounded velocity profile on ID " +
                                 std::to_string(kIds[i]));
      }
    }
    manual_profile_verified_ = true;
  }

  void cancel_probe() noexcept {
    probe_pending_ = false;
    probe_until_.reset();
  }

  void torque_off_locked() {
    cancel_probe();
    manual_profile_verified_ = false;
    theoretical_q_.reset();
    last_corrected_q_.reset();
    commanded_degrees_.reset();
    std::string first_error;
    for (uint8_t id : ids_) {
      try {
        write1(id, kTorqueEnable, 0);
      } catch (const std::exception& error) {
        if (first_error.empty()) first_error = error.what();
      }
    }
    torque_enabled_ = false;
    if (!first_error.empty()) throw std::runtime_error(first_error);
    current_trace_.finish();
  }

  void write_arm_degrees(const std::array<double, 4>& degrees) {
    writer_.clearParam();
    std::array<std::array<uint8_t, 4>, 4> data{};
    for (int i = 0; i < 4; ++i) {
      const double high = i == 0
                              ? std::min(config_.linear_motor_limit_deg,
                                         config_.motor_max_deg[i])
                              : config_.motor_max_deg[i];
      const uint32_t tick = static_cast<uint32_t>(tick_for_degrees(
          degrees[i], config_.motor_direction[i], config_.motor_min_deg[i], high));
      for (int byte = 0; byte < 4; ++byte) {
        data[i][byte] = static_cast<uint8_t>((tick >> (8 * byte)) & 0xff);
      }
      if (!writer_.addParam(kIds[i], data[i].data())) {
        throw std::runtime_error("failed to prepare Dynamixel sync write");
      }
    }
    check_result(writer_.txPacket(), 0, 254);
  }

  void read_positions(std::array<int32_t, 5>& ticks) {
    check_result(reader_.txRxPacket(), 0, 254);
    for (size_t index = 0; index < ids_.size(); ++index) {
      if (!reader_.isAvailable(kIds[index], kPresentPosition, 4)) {
        throw std::runtime_error("missing Dynamixel position sample");
      }
      ticks[index] = static_cast<int32_t>(
          reader_.getData(kIds[index], kPresentPosition, 4));
    }
  }

  int32_t read_current(uint8_t id) {
    uint16_t raw = 0;
    uint8_t error = 0;
    const int result = packet_->read2ByteTxRx(
        port_.get(), id, kPresentCurrent, &raw, &error);
    check_result(result, error, id);
    return static_cast<int32_t>(std::lround(static_cast<int16_t>(raw) * kCurrentUnitMa));
  }

  void sample_locked() {
    std::array<int32_t, 5> ticks{};
    read_positions(ticks);
    std::array<int32_t, 5> currents{};
    for (size_t index = 0; index < 4; ++index) {
      currents[index] = read_current(kIds[index]);
    }
    int32_t claw_load_permille = -1;
    if (ids_.size() == 5) {
      uint16_t raw_load = 0;
      uint8_t load_error = 0;
      const int load_result = packet_->read2ByteTxRx(
          port_.get(), kIds[4], kPresentLoad, &raw_load, &load_error);
      check_result(load_result, load_error, kIds[4]);
      const int32_t signed_load = static_cast<int16_t>(raw_load);
      claw_load_permille = std::min(1000, std::abs(signed_load));
    }
    snapshot_.sampled_monotonic_s = monotonic_seconds();
    std::copy(ticks.begin(), ticks.end(), snapshot_.ticks);
    std::copy(currents.begin(), currents.end(), snapshot_.currents_ma);
    snapshot_.claw_load_permille = claw_load_permille;
    snapshot_.valid = 1;
    read_failures_ = 0;
    if (torque_enabled_) current_trace_.observe(snapshot_.sampled_monotonic_s, currents, ticks[1]);
    if (ids_.size() == 5) update_claw_contact_locked(ticks[4], claw_load_permille);
    for (size_t index = 0; index < 4; ++index) {
      // Gripper address 126 is an estimated load value, not a current sample.
      // Only the four arm-axis current readings participate in this limit.
      const int32_t limit = kIds[index] == 2 && roll_current_limit_ma_ > 0
                                ? roll_current_limit_ma_ : config_.current_limit_ma;
      if (std::abs(currents[index]) > limit) {
        // One immediate ID 2 confirmation, never a delay of a monitor period.
        // A second excursion, another axis over limit, an invalid read or the
        // peak ceiling takes the normal latched torque-off path.
        if (index == 1 && probe_until_ && std::chrono::steady_clock::now() < *probe_until_ &&
            std::abs(currents[1]) < 4400 && std::abs(currents[2]) <= limit &&
            std::abs(currents[3]) <= limit) {
          cancel_probe();
          try {
            const int32_t confirm = read_current(kIds[1]);
            current_trace_.confirm_roll(confirm, monotonic_seconds());
            if (std::abs(confirm) <= limit) continue;
            trip_fault_locked("motor current limit exceeded: ID 2 measured " +
                              std::to_string(currents[1]) + " then " + std::to_string(confirm) +
                              " mA (limit " + std::to_string(limit) + " mA)");
          } catch (const std::exception& error) {
            trip_fault_locked("ID 2 overcurrent " + std::to_string(currents[1]) +
                              " mA, confirmation failed: " + error.what());
          }
          return;
        }
        trip_fault_locked("motor current limit exceeded: ID " +
                          std::to_string(kIds[index]) + " measured " +
                          std::to_string(currents[index]) + " mA (limit " +
                          std::to_string(limit) + " mA)");
        break;
      }
    }
  }

  void update_claw_contact_locked(int32_t position_tick, int32_t load_permille) {
    if (!claw_closing_ || claw_contact_hold_ || !claw_goal_tick_) {
      return;
    }
    const int32_t remaining = std::abs(*claw_goal_tick_ - position_tick);
    const bool loaded = load_permille >= config_.claw_contact_load_permille;
    const double now = monotonic_seconds();
    const bool hard_load = load_permille >= 900;
    // XL430 address 126 reports estimated load, not measured current. A soft
    // object can keep compressing while the claw is still moving, so detect a
    // sustained load before waiting for a position stall. A near-limit load
    // holds immediately; lower loads use the configured persistence window.
    if (remaining > config_.claw_stall_position_ticks && loaded) {
      if (!claw_stall_since_) claw_stall_since_ = now;
      if (hard_load || now - *claw_stall_since_ >= config_.claw_contact_stall_s) {
        // Keep the object at the point of first sustained contact instead of
        // continuing to chase the fully-closed position.
        write4(kIds[4], kGoalPosition, static_cast<uint32_t>(position_tick));
        claw_goal_tick_ = position_tick;
        claw_contact_hold_tick_ = position_tick;
        claw_contact_hold_ = true;
        claw_closing_ = false;
        claw_stall_since_.reset();
        std::cerr << "[robot-arm] claw contact held at tick " << position_tick
                  << " (estimated load " << load_permille / 10.0 << "%)"
                  << std::endl;
      }
    } else {
      claw_stall_since_.reset();
    }
  }

  void trip_fault_locked(const std::string& reason) {
    if (!fault_.empty()) return;
    fault_ = reason;
    std::cerr << "[robot-arm] safety fault latched: " << fault_ << std::endl;
    try {
      torque_off_locked();
    } catch (const std::exception& error) {
      fault_ += "; torque disable failed: ";
      fault_ += error.what();
      std::cerr << "[robot-arm] " << fault_ << std::endl;
    }
  }

  void monitor_loop() {
    const auto telemetry_period = std::chrono::duration<double>(config_.monitor_period_s);
    auto next_telemetry = std::chrono::steady_clock::now();
    while (!stop_monitor_) {
      std::this_thread::sleep_for(kControlPeriod);
      if (stop_monitor_) break;
      std::lock_guard<std::mutex> guard(mutex_);
      if (!opened_ || !fault_.empty()) continue;
      const auto now = std::chrono::steady_clock::now();
      const double elapsed_s = std::chrono::duration<double>(now - last_control_at_).count();
      last_control_at_ = now;
      if (now >= next_telemetry) {
        next_telemetry = now +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                telemetry_period);
        try {
          sample_locked();
        } catch (const std::exception& error) {
          cancel_probe();
          ++read_failures_;
          if (read_failures_ >= config_.read_failure_limit) {
            trip_fault_locked("hardware telemetry unavailable after " +
                              std::to_string(read_failures_) +
                              " reads: " + error.what());
          }
          continue;
        }
      }
      if (!fault_.empty() || !torque_enabled_ || !theoretical_q_ || !commanded_degrees_) continue;
      try {
        const auto corrected = elesim_arm::correct_q(
            *theoretical_q_, current_imu_locked(), model_);
        const auto next = elesim_arm::limit_motor_step(
            *commanded_degrees_, map_q(config_, corrected),
            config_.max_motor_velocity_deg_s, elapsed_s);
        if (*commanded_degrees_ != next) {
          write_arm_degrees(next);
          commanded_degrees_ = next;
        }
      } catch (const std::exception& error) {
        trip_fault_locked(std::string("local control failed: ") + error.what());
      }
    }
  }

  std::string device_;
  ElesimArmConfig config_;
  bool manual_profile_verified_ = false;
  int32_t roll_current_limit_ma_ = 0;
  std::unique_ptr<dynamixel::PortHandler> port_;
  dynamixel::PacketHandler* packet_;
  dynamixel::GroupSyncWrite writer_;
  dynamixel::GroupSyncRead reader_;
  std::vector<uint8_t> ids_ = std::vector<uint8_t>(kIds.begin(), kIds.end());
  std::mutex mutex_;
  std::thread monitor_;
  std::atomic<bool> stop_monitor_{false};
  bool opened_ = false;
  bool torque_enabled_ = false;
  bool ever_enabled_ = false;
  bool probe_requested_ = false;
  bool probe_pending_ = false;
  std::optional<std::chrono::steady_clock::time_point> probe_until_;
  std::string fault_;
  int read_failures_ = 0;
  elesim_arm::CurrentTrace current_trace_;
  ElesimArmSnapshot snapshot_{};
  std::optional<int32_t> claw_goal_tick_;
  std::optional<double> claw_stall_since_;
  int32_t claw_contact_hold_tick_ = 0;
  bool claw_closing_ = false;
  bool claw_contact_hold_ = false;
  std::optional<std::array<double, 4>> theoretical_q_;
  std::optional<std::array<double, 4>> last_corrected_q_;
  std::optional<std::array<double, 4>> commanded_degrees_;
  std::chrono::steady_clock::time_point last_control_at_{};
  elesim_arm::ImuSample imu_{};
  elesim_arm::Program model_ = elesim_arm::identity_program();
  std::string model_id_ = "identity";
  int model_version_ = 1;
};

template <typename Function>
int guarded(Function&& function, char* error, size_t error_size) {
  try {
    function();
    copy_error("", error, error_size);
    return 0;
  } catch (const std::exception& caught) {
    copy_error(caught.what(), error, error_size);
    return -1;
  } catch (...) {
    copy_error("unknown native arm failure", error, error_size);
    return -1;
  }
}

ArmController& arm(void* handle) {
  if (!handle) throw std::invalid_argument("null arm controller");
  return *static_cast<ArmController*>(handle);
}

}  // namespace

extern "C" {

int elesim_arm_abi_version() { return 6; }

void* elesim_arm_create(const char* device, const ElesimArmConfig* config,
                        char* error, size_t error_size) {
  ArmController* result = nullptr;
  const int status = guarded(
      [&] {
        if (!device || !config) throw std::invalid_argument("missing arm config");
        result = new ArmController(device, *config);
      },
      error, error_size);
  return status == 0 ? result : nullptr;
}

int elesim_arm_set_claw_enabled(void* handle, int32_t enabled, char* error, size_t size) {
  return guarded([&] {
    if (enabled != 0 && enabled != 1) throw std::invalid_argument("invalid claw option");
    arm(handle).set_claw_enabled(enabled != 0);
  }, error, size);
}
int elesim_arm_set_roll_current_limit_ma(void* handle, int32_t limit, char* error, size_t size) {
  return guarded([&] { arm(handle).set_roll_current_limit_ma(limit); }, error, size);
}
int elesim_arm_open(void* handle, char* error, size_t size) {
  return guarded([&] { arm(handle).open(); }, error, size);
}
int elesim_arm_measure_home_once(void* handle, char* error, size_t size) {
  return guarded([&] { arm(handle).measure_home_once(); }, error, size);
}
int elesim_arm_manual_q(void* handle, const double* q, char* error, size_t size) {
  return guarded([&] { arm(handle).command_q(q, true); }, error, size);
}

int elesim_arm_command_q(void* handle, const double* q, char* error, size_t size) {
  return guarded([&] { arm(handle).command_q(q); }, error, size);
}
int elesim_arm_select_model(void* handle, const char* id, int32_t version,
                            const ElesimArmProgram* program,
                            char* error, size_t size) {
  return guarded([&] { arm(handle).select_model(id, version, program); }, error, size);
}
int elesim_arm_submit_imu(void* handle, const ElesimImuSample* sample,
                          char* error, size_t size) {
  return guarded([&] { arm(handle).submit_imu(sample); }, error, size);
}
int elesim_arm_command_claw(void* handle, double degrees, char* error, size_t size) {
  return guarded([&] { arm(handle).command_claw(degrees); }, error, size);
}
int elesim_arm_torque_on(void* handle, char* error, size_t size) {
  return guarded([&] { arm(handle).torque_on(); }, error, size);
}
int elesim_arm_torque_off(void* handle, char* error, size_t size) {
  return guarded([&] { arm(handle).torque_off(); }, error, size);
}
int elesim_arm_safe_hold(void* handle, char* error, size_t size) {
  return guarded([&] { arm(handle).safe_hold(); }, error, size);
}
int elesim_arm_clear_fault(void* handle, char* error, size_t size) {
  return guarded([&] { arm(handle).clear_fault(); }, error, size);
}
int elesim_arm_reboot_faulted_motor(void* handle, int32_t* motor_id,
                                    char* error, size_t size) {
  return guarded([&] {
    if (!motor_id) throw std::invalid_argument("missing reboot motor output");
    *motor_id = arm(handle).reboot_faulted_motor();
  }, error, size);
}
int elesim_arm_snapshot(void* handle, ElesimArmSnapshot* snapshot,
                        char* fault, size_t fault_size) {
  try {
    if (!snapshot) throw std::invalid_argument("missing snapshot output");
    std::string fault_value;
    *snapshot = arm(handle).snapshot(fault_value);
    copy_error(fault_value, fault, fault_size);
    return 0;
  } catch (const std::exception& error) {
    copy_error(error.what(), fault, fault_size);
    return -1;
  }
}
int elesim_arm_close(void* handle, char* error, size_t size) {
  return guarded([&] { arm(handle).close(); }, error, size);
}
void elesim_arm_destroy(void* handle) {
  delete static_cast<ArmController*>(handle);
}
int elesim_arm_map_q(const ElesimArmConfig* config, const double* q,
                     double* motor_degrees) {
  if (!config || !q || !motor_degrees) return -1;
  try {
    std::array<double, 4> input{};
    std::copy(q, q + 4, input.begin());
    const auto mapped = map_q(*config, elesim_arm::correct_q(
        input, {}, elesim_arm::identity_program()));
    std::copy(mapped.begin(), mapped.end(), motor_degrees);
    return 0;
  } catch (...) {
    return -1;
  }
}
int elesim_arm_eval_model(const ElesimArmProgram* raw_program, const double* q,
                          const double* imu_rpy, int32_t imu_valid,
                          double* corrected_q) {
  if (!raw_program || !q || !corrected_q) return -1;
  try {
    elesim_arm::Program candidate{};
    candidate.count = raw_program->count;
    if (candidate.count < 4 || candidate.count > 64) return -1;
    for (int i = 0; i < candidate.count; ++i) {
      const auto& node = raw_program->nodes[i];
      candidate.nodes[i] = {node.op, node.a, node.b, node.value};
    }
    std::copy(raw_program->outputs, raw_program->outputs + 4,
              candidate.outputs.begin());
    const auto program = elesim_arm::compile_program(candidate);
    std::array<double, 4> theoretical{};
    std::copy(q, q + 4, theoretical.begin());
    elesim_arm::ImuSample imu{};
    imu.valid = imu_valid != 0;
    if (imu_rpy != nullptr) std::copy(imu_rpy, imu_rpy + 3, imu.rpy.begin());
    const auto result = elesim_arm::correct_q(theoretical, imu, program);
    std::copy(result.begin(), result.end(), corrected_q);
    return 0;
  } catch (...) {
    return -1;
  }
}

}
