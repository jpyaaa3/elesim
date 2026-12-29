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
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <time.h>

namespace {

struct MissingFeedback : std::runtime_error {
  using std::runtime_error::runtime_error;
};

constexpr std::array<uint8_t, 5> kIds{1, 2, 3, 4, 5};
// W150, W150, W270, W150, XL430-W250. Address 126 means load only on the XL.
constexpr std::array<uint16_t, 5> kModels{1130, 1130, 1120, 1130, 1060};
constexpr uint16_t kModelNumber = 0;
constexpr uint16_t kTorqueEnable = 64;
constexpr uint16_t kVelocityIGain = 76;
constexpr uint16_t kPositionDGain = 80;
using GainBlock = std::array<uint8_t, 10>;
constexpr uint16_t kDriveMode = 10;
constexpr uint16_t kOperatingMode = 11;
constexpr uint8_t kPositionMode = 3;
constexpr uint8_t kCurrentBasedPositionMode = 5;
constexpr uint16_t kHomingOffset = 20;
constexpr uint16_t kCurrentLimit = 38;
constexpr uint16_t kMaxPositionLimit = 48;
constexpr uint16_t kMinPositionLimit = 52;
constexpr uint16_t kGoalCurrent = 102;
constexpr uint16_t kProfileAcceleration = 108;
constexpr uint16_t kProfileVelocity = 112;
constexpr uint16_t kGoalPosition = 116;
constexpr uint16_t kPresentCurrent = 126;
constexpr uint16_t kHardwareStatus = 70;
constexpr uint16_t kRealtimeTick = 120;
constexpr uint16_t kVoltage = 144;
constexpr uint16_t kTemperature = 146;

bool transport_failure(int rc) {
  return rc == COMM_RX_TIMEOUT || rc == COMM_RX_CORRUPT ||
         rc == COMM_RX_FAIL || rc == COMM_TX_FAIL;
}

struct AxisFeedback {
  uint8_t data[kTemperature + 1 - kTorqueEnable]{};
  uint8_t byte(int address) const { return data[address - kTorqueEnable]; }
  uint16_t word(int address) const { return byte(address) | (byte(address+1) << 8); }
  uint32_t dword(int address) const {
    return word(address) | (uint32_t(word(address+2)) << 16);
  }
};
constexpr uint16_t kPresentPosition = 132;
constexpr int kTickMax = 4095;
constexpr double kCurrentUnitMa = 2.69;
constexpr int kDefaultGoalCurrentMa = 4400;
constexpr uint16_t kMaxCurrentRaw = 2047;
constexpr auto kControlPeriod = std::chrono::milliseconds(5);

// Keep complete replies separate from the four-axis scan. A scan can fail
// after a good diagnostic reply, or stop before the gripper is reached.
struct DiagnosticWindow {
  struct Entry {
    int64_t mono_ms;
    uint8_t id;
    int rc;
    uint8_t error;
    AxisFeedback axis;
  };
  std::array<Entry, 256> samples{};
  size_t count = 0;

  void record(double now, uint8_t id, int rc, uint8_t error,
              const AxisFeedback& axis) noexcept {
    samples[count++ % samples.size()] = {std::llround(now * 1000), id, rc, error, axis};
  }

  std::string format() const {
    if (!count) return {};
    std::ostringstream out;
    const size_t first = count - std::min(count, samples.size());
    out << "[robot-arm] diagnostics samples=" << count << " omitted=" << first
        << " recent(mono_ms,id,rc,packet_error,torque,ma,load_permille,"
           "voltage_dV,realtime_ms,temperature_C,hardware_error)=";
    for (size_t i = first; i < count; ++i) {
      const auto& s = samples[i % samples.size()];
      out << (i == first ? "" : "|") << s.mono_ms << ',' << int(s.id)
          << ',' << s.rc << ',' << int(s.error);
      // An alert bit alone still carries data. A failed read does not.
      if (s.rc != COMM_SUCCESS || (s.error & 0x7f)) {
        out << ",-,-,-,-,-,-,-";
        continue;
      }
      const auto& axis = s.axis;
      const auto effort = static_cast<int16_t>(axis.word(kPresentCurrent));
      out << ',' << int(axis.byte(kTorqueEnable)) << ',';
      if (s.id == 5) out << "-," << std::min(1000, std::abs(effort));
      else out << std::lround(effort * kCurrentUnitMa) << ",-";
      out << ',' << axis.word(kVoltage) << ',' << axis.word(kRealtimeTick)
          << ',' << int(axis.byte(kTemperature)) << ',' << int(axis.byte(kHardwareStatus));
    }
    return out.str();
  }
};

// XM540: 2.69 mA per count. Floor in integer arithmetic so a requested
// ceiling can never round up. Only an explicit zero may disable effort.
uint16_t current_raw(int32_t ma) {
  if (ma < 0 || (ma > 0 && ma < 3) || ma > kMaxCurrentRaw * 269 / 100)
    throw std::invalid_argument("goal_current_ma must be zero or 3..5506");
  return static_cast<uint16_t>(ma * 100 / 269);
}

struct AxisLimits {
  uint32_t min_tick = 0;
  uint32_t max_tick = kTickMax;
  uint16_t device_current_raw = 0;

  bool exceeds_current(int32_t ma, int32_t trip_ma) const {
    return ma > trip_ma || int64_t(ma) * 100 > device_current_raw * 269;
  }

  void check_position(uint8_t id, int64_t tick) const {
    if (tick < min_tick || tick > max_tick)
      throw std::runtime_error("motor position outside permitted range ID " +
                               std::to_string(id) + " tick " + std::to_string(tick));
  }
};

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

  void set_motor_gains(int32_t id, const int32_t* gains) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) throw std::runtime_error("motor gains require a closed bus");
    if (!gains || id < 1 || id > 4) throw std::invalid_argument("invalid gain configuration");
    GainBlock block{};
    for (size_t i = 0; i < block.size() / 2; ++i) {
      if (gains[i] < 0 || gains[i] > 16383) throw std::invalid_argument("gain out of range");
      block[2 * i] = static_cast<uint8_t>(gains[i]);
      block[2 * i + 1] = static_cast<uint8_t>(gains[i] >> 8);
    }
    motor_gains_[id - 1] = block;
  }

  void set_startup_current(int32_t id, int32_t ma) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) throw std::runtime_error("startup current requires a closed bus");
    if (id < 1 || id > 4) throw std::invalid_argument("invalid XM540 ID");
    current_raw(ma);
    startup_current_ma_[id - 1] = ma;
  }

  void set_motor_tuning(int32_t id, const int32_t* pid, int32_t ma) {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    require_healthy();
    if (!torque_enabled_) throw std::runtime_error("arm torque is off");
    if (id < 1 || id > 4 || (!pid && ma == -1))
      throw std::invalid_argument("invalid motor tuning request");
    const auto index = static_cast<size_t>(id - 1);
    std::array<uint8_t, 6> gains{};
    if (pid) {
      for (size_t i = 0; i < 3; ++i) {
        const auto value = pid[2 - i];  // Wire order is D, I, P.
        if (value < 0 || value > 16383) throw std::invalid_argument("gain out of range");
        gains[2*i] = static_cast<uint8_t>(value);
        gains[2*i+1] = static_cast<uint8_t>(value >> 8);
      }
    }
    const auto& limits = limits_[index];
    const uint16_t desired = ma == -1 ? 0 : current_raw(ma);
    if (ma != -1 && limits.exceeds_current(ma, current_limit_ma(id)))
      throw std::invalid_argument("Goal Current exceeds motor current limit ID " + std::to_string(id));

    apply_tuning_locked(id, pid ? &gains : nullptr, ma == -1 ? std::nullopt :
                        std::optional<uint16_t>(desired));
  }

  void set_arm_profile(bool compliant) {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    require_healthy();
    if (!torque_enabled_) throw std::runtime_error("arm torque is off");
    // P, D in register units. Velocity PI and the XL430 are left alone.
    constexpr int pd[4][2] = {{110, 8}, {950, 55}, {240, 260}, {180, 150}};
    std::array<std::array<uint8_t, 6>, 4> gains{};
    auto currents = startup_raw_;
    for (size_t i = 0; i < gains.size(); ++i) {
      const auto id = kIds[i];
      if (!motor_gains_[i]) throw std::runtime_error("missing startup gains");
      if (compliant) {
        if (limits_[i].exceeds_current(4000, current_limit_ma(id)))
          throw std::invalid_argument("4000 mA exceeds limit ID " + std::to_string(id));
        currents[i] = current_raw(4000);
        for (size_t j = 0; j < 2; ++j) {
          const auto offset = j == 0 ? 4 : 0;
          gains[i][offset] = static_cast<uint8_t>(pd[i][j]);
          gains[i][offset+1] = static_cast<uint8_t>(pd[i][j] >> 8);
        }
      } else {
        std::copy_n(motor_gains_[i]->begin() + 4, 6, gains[i].begin());
      }
    }
    // Validate every cap before the first write. A bus fault during the
    // sequence enters the same hold/shutdown path as single-axis tuning.
    for (size_t i = 0; i < gains.size(); ++i)
      apply_tuning_locked(kIds[i], &gains[i], currents[i]);
  }

  void apply_tuning_locked(uint8_t id, const std::array<uint8_t, 6>* gains,
                           std::optional<uint16_t> desired) {
    const auto index = static_cast<size_t>(id - 1);
    const auto& limits = limits_[index];
    // EEPROM is locked while energized. Verify actual torque and mode under
    // the same bus lock as both writes. Never change torque or a position goal.
    try {
      const auto axis = read_axis(index);
      if (axis_over_limit(index, axis)) throw std::runtime_error(fault_);
      if (axis.byte(kTorqueEnable) != 1)
        throw MissingFeedback("unexpected torque OFF ID " + std::to_string(id));
      verify_mode(id, kCurrentBasedPositionMode);
      if (axis.dword(kPresentPosition) > kTickMax)
        AxisLimits{}.check_position(id, static_cast<int32_t>(read_register<uint32_t>(id, kPresentPosition)));
      // These are constraints on the active setpoint. A small measured
      // overshoot does not turn a valid in-range goal into a bad one.
      limits.check_position(id, static_cast<int32_t>(axis.dword(kGoalPosition)));
      const auto before = axis.word(kGoalCurrent);
      if (before > limits.device_current_raw || before * 269 > int64_t(current_limit_ma(id)) * 100)
        throw std::runtime_error("unexpected Goal Current ID " + std::to_string(id));
      // Keep the smaller of the two caps in effect while switching PID.
      if (desired && *desired < before) write_current(id, *desired);
      if (gains) write_gains(id, kPositionDGain, *gains);
      if (desired && *desired > before) write_current(id, *desired);
    } catch (const MissingFeedback& error) {
      ++read_failures_;
      begin_hold(error);
      throw;
    } catch (const std::exception& error) {
      trip_fault_locked(error.what());
      throw;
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
    const auto corrected =
        elesim_arm::correct_q(theoretical, current_imu_locked(), model_);
    const auto degrees = map_q(config_, corrected);
    // Reject an unreachable automatic endpoint before the first slew step.
    if (torque_enabled_ && !manual) {
      for (size_t i = 0; i < degrees.size(); ++i) checked_tick(i, degrees[i]);
    }
    if (manual) {
      if (!torque_enabled_) throw std::runtime_error("arm torque is off");
      verify_manual_profile();
      // The servo owns the entire move. Never let an older streamed goal
      // overwrite this write or use the endpoint as a measured start.
      theoretical_q_.reset();
      commanded_degrees_.reset();
      write_arm_degrees(degrees);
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
    if (ids_.size() != 5) throw std::runtime_error("claw_not_installed");
    const auto tick = tick_for_degrees(degrees, 1, 230.0, 340.0);
    int32_t measured_tick = snapshot_.valid ? snapshot_.ticks[4] : -1;
    if (measured_tick < 0) {
      std::array<int32_t, 5> ticks{};
      try {
        read_positions(ticks);
      } catch (const MissingFeedback& missing) {
        begin_hold(missing);
        throw;
      }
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
      for (uint8_t id : ids_) {
        const auto model = read_register<uint16_t>(id, kModelNumber);
        if (model != kModels[id - 1])
          throw std::runtime_error("unexpected motor model ID " + std::to_string(id) +
                                   " expected " + std::to_string(kModels[id - 1]) +
                                   " read " + std::to_string(model));
      }
      for (uint8_t id : ids_) configure_mode(id);
      for (size_t index = 0; index < ids_.size(); ++index) {
        write4(kIds[index], kProfileVelocity,
               static_cast<uint32_t>(config_.profile_velocity[index]));
        write4(kIds[index], kProfileAcceleration,
               static_cast<uint32_t>(config_.profile_acceleration[index]));
      }
      // Mode changes reset gains and Goal Current. Verify before energizing ANY axis.
      for (size_t index = 0; index < motor_gains_.size(); ++index) {
        const auto id = kIds[index];
        if (!motor_gains_[index])
          throw std::runtime_error("missing motor gains ID " + std::to_string(id));
        write_gains(id, kVelocityIGain, *motor_gains_[index]);
        const auto& limits = limits_[index];
        auto goal = std::min(current_raw(std::min(kDefaultGoalCurrentMa, current_limit_ma(id))),
                             limits.device_current_raw);
        if (const auto ma = startup_current_ma_[index]) {
          if (limits.exceeds_current(*ma, current_limit_ma(id)))
            throw std::runtime_error("Goal Current exceeds motor current limit ID " + std::to_string(id));
          goal = current_raw(*ma);
        }
        write_current(id, goal);
        startup_raw_[index] = goal;
      }
      // Position-mode changes can reset multi-turn encoders. Read afterwards
      // and preload every goal before torque-on so no old goal can cause a jump.
      std::array<int32_t, 5> ticks{};
      read_positions(ticks);
      std::array<double, 4> degrees{};
      for (size_t i = 0; i < ids_.size(); ++i) {
        limits_[i].check_position(kIds[i], ticks[i]);
        write4(kIds[i], kGoalPosition, static_cast<uint32_t>(ticks[i]));
        if (read_register<uint32_t>(kIds[i], kGoalPosition) != static_cast<uint32_t>(ticks[i]))
          throw std::runtime_error("goal preload mismatch ID " + std::to_string(kIds[i]));
        if (i < 4) {
          const int oriented = config_.motor_direction[i] < 0 ? kTickMax - ticks[i] : ticks[i];
          degrees[i] = static_cast<double>(oriented) * 360.0 / kTickMax;
        }
      }
      commanded_degrees_ = degrees;
      last_control_at_ = std::chrono::steady_clock::now();
      for (uint8_t id : ids_) write1(id, kTorqueEnable, 1);
      for (uint8_t id : ids_) verify_torque(id, 1);
      torque_enabled_ = true;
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
    theoretical_q_.reset();
    last_corrected_q_.reset();
    if (!torque_enabled_ || communication_hold_) return;
    const auto degrees = measured_degrees();
    write_arm_degrees(degrees);
    commanded_degrees_ = degrees;
    last_control_at_ = std::chrono::steady_clock::now();
  }

  std::array<double, 4> measured_degrees() {
    std::array<int32_t, 5> ticks{};
    try {
      read_positions(ticks);
    } catch (const MissingFeedback& error) {
      ++read_failures_;
      begin_hold(error);
      throw;
    }
    std::array<double, 4> degrees{};
    for (int i = 0; i < 4; ++i) {
      const int tick = ticks[i];
      limits_[i].check_position(kIds[i], tick);
      const int oriented = config_.motor_direction[i] < 0 ? kTickMax - tick : tick;
      degrees[i] = static_cast<double>(oriented) * 360.0 / kTickMax;
    }
    return degrees;
  }

  void clear_fault() {
    std::lock_guard<std::mutex> guard(mutex_);
    require_open();
    if (torque_enabled_) throw std::runtime_error("torque_must_be_off");
    for (auto id : ids_) {
      observed_[id - 1] = -1;
      uint8_t torque = 1, error = 0;
      const int rc = packet_->read1ByteTxRx(port_.get(), id, kTorqueEnable, &torque, &error);
      check_result(rc, error, id);
      if (torque <= 1) observed_[id - 1] = torque;
      if (torque != 0) throw std::runtime_error("torque_must_be_off");
    }
    fault_.clear();
    read_failures_ = 0;
    try {
      sample_locked();
      require_healthy();
      communication_hold_ = false;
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

    // A fault can precede the first torque-on preflight. Recheck EEPROM
    // without clearing the device's latched hardware alert.
    check_drive_mode(motor_id, true);
    const auto recovery_limits = read_position_limits(motor_id, true);
    // A shutdown reboot may restore Torque Enable. Before reboot, replace the
    // possibly stale goal with the latest measured position. This is only
    // attempted while torque is off and the hardware error is latched.
    std::array<int32_t, 5> ticks{};
    read_positions(ticks);
    const int32_t present_tick = ticks[static_cast<size_t>(motor_id - 1)];
    if (present_tick < 0 || present_tick > kTickMax) {
      throw std::runtime_error("faulted_motor_position_unavailable");
    }
    recovery_limits.check_position(motor_id, present_tick);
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

    observed_.fill(0);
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

  ElesimArmSnapshot snapshot(std::string& fault, int32_t* holding, int32_t* axes) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto result = snapshot_;
    if (axes) std::copy(observed_.begin(), observed_.end(), axes);
    result.torque_enabled = std::find(observed_.begin(), observed_.end(), 1) != observed_.end();
    result.read_failures = read_failures_;
    copy_error(model_id_, result.model_id, sizeof(result.model_id));
    result.model_version = model_version_;
    result.imu_valid = current_imu_locked().valid ? 1 : 0;
    fault = fault_;
    if (holding) *holding = communication_hold_;
    return result;
  }

  std::string take_current_log() {
    elesim_arm::CurrentTrace<256> window;
    DiagnosticWindow diagnostics;
    std::array<int32_t, 4> limits{};
    {
      std::lock_guard<std::mutex> guard(mutex_);
      window = current_log_;
      current_log_.reset();
      diagnostics = diagnostics_;
      diagnostics_.count = 0;
      for (size_t axis = 0; axis < limits.size(); ++axis)
        limits[axis] = current_limit_ma(kIds[axis]);
    }
    auto report = window.format_window(limits);
    if (diagnostics.count) {
      if (!report.empty()) report += '\n';
      report += diagnostics.format();
    }
    return report;
  }

 private:
  int32_t current_limit_ma(uint8_t id) const {
    return id == 2 && roll_current_limit_ma_ > 0
               ? roll_current_limit_ma_ : config_.current_limit_ma;
  }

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
    if (torque_enabled_ && address == kGoalPosition)
      check_motion_io(result, error, id);
    else
      check_result(result, error, id);
  }

  void check_motion_io(int result, uint8_t error, uint8_t id) {
    try {
      check_feedback(result, error, id);
    } catch (const MissingFeedback& missing) {
      begin_hold(missing);
      throw;
    }
  }

  template <typename T>
  T read_register(uint8_t id, uint16_t address, bool allow_hardware_alert = false) {
    T value{};
    uint8_t error = 0;
    int rc;
    if constexpr (sizeof(T) == 1)
      rc = packet_->read1ByteTxRx(port_.get(), id, address, &value, &error);
    else if constexpr (sizeof(T) == 2)
      rc = packet_->read2ByteTxRx(port_.get(), id, address, &value, &error);
    else
      rc = packet_->read4ByteTxRx(port_.get(), id, address, &value, &error);
    if (allow_hardware_alert)
      check_result_allow_hardware_alert(rc, error, id);
    else
      check_feedback(rc, error, id);
    return value;
  }

  void verify_mode(uint8_t id, uint8_t expected) {
    if (read_register<uint8_t>(id, kOperatingMode) != expected)
      throw std::runtime_error("operating mode mismatch ID " + std::to_string(id));
  }

  void check_drive_mode(uint8_t id, bool allow_hardware_alert = false) {
    // Torque On by Goal Update would defeat the all-axis preload barrier.
    if (read_register<uint8_t>(id, kDriveMode, allow_hardware_alert) & 0x08)
      throw std::runtime_error("unsafe Drive Mode: automatic torque ON ID " + std::to_string(id));
  }

  AxisLimits read_position_limits(uint8_t id, bool allow_hardware_alert = false) {
    AxisLimits limits;
    limits.min_tick = read_register<uint32_t>(id, kMinPositionLimit, allow_hardware_alert);
    limits.max_tick = read_register<uint32_t>(id, kMaxPositionLimit, allow_hardware_alert);
    if (limits.min_tick > limits.max_tick || limits.max_tick > kTickMax)
      throw std::runtime_error("invalid position limits ID " + std::to_string(id));
    return limits;
  }

  void configure_mode(uint8_t id) {
    check_drive_mode(id);
    if (id != 5) {
      // Mode 5 honors offsets ignored by mode 3 and ignores the EEPROM
      // single-turn goal limits. Keep the calibrated frame and bounds.
      const auto offset = static_cast<int32_t>(read_register<uint32_t>(id, kHomingOffset));
      if (offset < -1024 || offset > 1024)
        throw std::runtime_error("incompatible Homing Offset ID " + std::to_string(id));
      auto& limits = limits_[id - 1];
      limits = read_position_limits(id);
      const auto device_limit = read_register<uint16_t>(id, kCurrentLimit);
      if (!device_limit || device_limit > kMaxCurrentRaw)
        throw std::runtime_error("invalid EEPROM Current Limit ID " + std::to_string(id));
      limits.device_current_raw = device_limit;
    }
    const uint8_t mode = id == 5 ? kPositionMode : kCurrentBasedPositionMode;
    if (read_register<uint8_t>(id, kOperatingMode) != mode) {
      write1(id, kOperatingMode, mode);
      verify_mode(id, mode);
    }
  }

  void write_current(uint8_t id, uint16_t value) {
    uint8_t error = 0;
    const int rc = packet_->write2ByteTxRx(port_.get(), id, kGoalCurrent, value, &error);
    check_feedback(rc, error, id);
    const auto measured = read_register<uint16_t>(id, kGoalCurrent);
    if (measured != value)
      throw std::runtime_error("Goal Current mismatch ID " + std::to_string(id) +
                               " expected " + std::to_string(value) +
                               " read " + std::to_string(measured));
  }

  template <size_t N>
  void write_gains(uint8_t id, uint16_t start, std::array<uint8_t, N> expected) {
    std::array<uint8_t, N> actual{};
    uint8_t error = 0;
    const int write = packet_->writeTxRx(port_.get(), id, start, expected.size(),
                                         expected.data(), &error);
    check_feedback(write, error, id);
    error = 0;
    const int read = packet_->readTxRx(port_.get(), id, start, actual.size(),
                                       actual.data(), &error);
    check_feedback(read, error, id);
    for (size_t offset = 0; offset < actual.size(); offset += 2) {
      const int requested = expected[offset] | (expected[offset + 1] << 8);
      const int measured = actual[offset] | (actual[offset + 1] << 8);
      if (requested != measured)
        throw std::runtime_error("gain mismatch ID " + std::to_string(id) +
                                 " address " + std::to_string(start + offset) +
                                 " expected " + std::to_string(requested) +
                                 " read " + std::to_string(measured));
    }
  }

  void verify_manual_profile() {
    if (manual_profile_verified_) return;
    // Drive Mode bit 2 changes the velocity register to a duration in ms.
    // Check once per torque cycle before delegating motion to the servos.
    for (int i = 0; i < 4; ++i) {
      uint8_t mode = 0, error = 0;
      uint32_t velocity = 0;
      int result = packet_->read1ByteTxRx(port_.get(), kIds[i], kDriveMode, &mode, &error);
      check_motion_io(result, error, kIds[i]);
      result = packet_->read4ByteTxRx(port_.get(), kIds[i], kProfileVelocity, &velocity, &error);
      check_motion_io(result, error, kIds[i]);
      if ((mode & 4) || !velocity || velocity != static_cast<uint32_t>(config_.profile_velocity[i]) ||
          velocity * (0.229 * 6.0) > config_.max_motor_velocity_deg_s[i]) {
        throw std::runtime_error("manual arm needs a bounded velocity profile on ID " +
                                 std::to_string(kIds[i]));
      }
    }
    manual_profile_verified_ = true;
  }

  void verify_torque(uint8_t id, uint8_t expected) {
    observed_[id - 1] = -1;
    uint8_t value = 0, error = 0;
    const int rc = packet_->read1ByteTxRx(port_.get(), id, kTorqueEnable, &value, &error);
    check_result_allow_hardware_alert(rc, error, id);
    if (value <= 1) observed_[id - 1] = value;
    std::cerr << "[robot-arm] id=" << int(id) << " torque_request=" << int(expected)
              << " torque_readback=" << int(value) << std::endl;
    if (value != expected)
      throw std::runtime_error("torque readback mismatch ID " + std::to_string(id));
    check_result(rc, error, id);
  }

  void torque_off_locked() {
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
    // Attempt every disable before spending bus time on confirmation.
    for (uint8_t id : ids_) {
      try {
        verify_torque(id, 0);
      } catch (const std::exception& error) {
        if (first_error.empty()) first_error = error.what();
        std::cerr << "[robot-arm] torque_off id=" << int(id) << " " << error.what() << std::endl;
      }
    }
    current_trace_.finish();
    if (!first_error.empty()) throw std::runtime_error(first_error);
  }

  uint32_t checked_tick(size_t i, double degrees) const {
    const double high = i == 0
                            ? std::min(config_.linear_motor_limit_deg, config_.motor_max_deg[i])
                            : config_.motor_max_deg[i];
    const auto tick = tick_for_degrees(degrees, config_.motor_direction[i],
                                       config_.motor_min_deg[i], high);
    limits_[i].check_position(kIds[i], tick);
    return static_cast<uint32_t>(tick);
  }

  void write_arm_degrees(const std::array<double, 4>& degrees) {
    writer_.clearParam();
    std::array<std::array<uint8_t, 4>, 4> data{};
    for (int i = 0; i < 4; ++i) {
      const uint32_t tick = checked_tick(i, degrees[i]);
      for (int byte = 0; byte < 4; ++byte) {
        data[i][byte] = static_cast<uint8_t>((tick >> (8 * byte)) & 0xff);
      }
      if (!writer_.addParam(kIds[i], data[i].data())) {
        throw std::runtime_error("failed to prepare Dynamixel sync write");
      }
    }
    check_motion_io(writer_.txPacket(), 0, 254);
  }

  void read_positions(std::array<int32_t, 5>& ticks) {
    read_position_group(ticks);
    if (!torque_enabled_) return;
    // EEPROM limits constrain goals. They are not a trip threshold for
    // measured overshoot. Confirm a genuinely multi-turn reading using a
    // second coherent scan before invalidating the single-turn mapping.
    for (size_t i = 0; i < 4; ++i) {
      if (ticks[i] >= 0 && ticks[i] <= kTickMax) continue;
      read_position_group(ticks);
      for (size_t j = 0; j < 4; ++j)
        AxisLimits{}.check_position(kIds[j], ticks[j]);
      break;
    }
  }

  void read_position_group(std::array<int32_t, 5>& ticks) {
    check_feedback(reader_.txRxPacket(), 0, 254);
    for (size_t index = 0; index < ids_.size(); ++index) {
      if (!reader_.isAvailable(kIds[index], kPresentPosition, 4)) {
        throw MissingFeedback("missing Dynamixel position sample");
      }
      ticks[index] = static_cast<int32_t>(
          reader_.getData(kIds[index], kPresentPosition, 4));
    }
  }

  AxisFeedback read_axis(size_t index) {
    const auto id = ids_[index];
    AxisFeedback axis;
    uint8_t error = 0;
    const int rc = packet_->readTxRx(port_.get(), id, kTorqueEnable, sizeof(axis.data),
                                    axis.data, &error);
    const auto previous = observed_[index];
    observed_[index] = -1;
    const double now = monotonic_seconds();
    diagnostics_.record(now, id, rc, error, axis);
    if (rc != COMM_SUCCESS || (error & 0x7f)) {
      if (previous != -1 || now >= next_log_[index]) {
        std::cerr << "[robot-arm] id=" << int(id) << " torque=unknown rc=" << rc
                  << " packet_error=" << int(error) << std::endl;
        next_log_[index] = now + 1;
      }
      check_feedback(rc, error, id);
    }
    const auto torque = axis.byte(kTorqueEnable);
    if (torque <= 1) observed_[index] = torque;
    const auto status = axis.byte(kHardwareStatus);
    if (previous != torque || now >= next_log_[index] || error || status) {
      std::cerr << "[robot-arm] id=" << int(id) << " torque=" << int(torque)
                << " realtime_ms=" << axis.word(kRealtimeTick)
                << " voltage_dV=" << axis.word(kVoltage)
                << " temperature_C=" << int(axis.byte(kTemperature))
                << " hardware_error=" << int(status)
                << " position_tick=" << static_cast<int32_t>(axis.dword(kPresentPosition))
                << " goal_tick=" << static_cast<int32_t>(axis.dword(kGoalPosition))
                << " effort_raw=" << int16_t(axis.word(kPresentCurrent));
      if (id != 5) {
        std::cerr << " position_pid=" << axis.word(kPositionDGain + 4)
                  << '/' << axis.word(kPositionDGain + 2) << '/' << axis.word(kPositionDGain)
                  << " goal_current_raw=" << int16_t(axis.word(kGoalCurrent));
      }
      std::cerr << std::endl;
      next_log_[index] = now + 1;
    }
    check_result(rc, error, id);
    if (status || torque > 1)
      throw std::runtime_error("invalid hardware status ID " + std::to_string(id));
    return axis;
  }

  void sample_locked() {
    std::array<int32_t, 5> ticks{};
    read_positions(ticks);
    elesim_arm::CurrentReading reading;
    reading.roll_tick = ticks[1];
    reading.torque_enabled = torque_enabled_;
    int32_t claw_load_permille = -1;
    // Replace one effort read per cycle with a full diagnostic read.
    const auto probe = diagnostic_index_;
    diagnostic_index_ = (probe + 1) % ids_.size();
    for (size_t index = 0; index < ids_.size(); ++index) {
      const auto id = ids_[index];
      uint16_t raw = 0;
      if (index == probe) {
        raw = read_axis(index).word(kPresentCurrent);
      } else {
        uint8_t error = 0;
        const int rc = packet_->read2ByteTxRx(port_.get(), id, kPresentCurrent, &raw, &error);
        if (rc != COMM_SUCCESS || (error & 0x7f))
          diagnostics_.record(monotonic_seconds(), id, rc, error, {});
        check_feedback(rc, error, id);
      }
      const auto effort = static_cast<int16_t>(raw);
      if (id == 5) {
        claw_load_permille = std::min(1000, std::abs(effort));
      } else {
        reading.ma[index] = static_cast<int32_t>(std::lround(effort * kCurrentUnitMa));
        if (over_limit(id, reading)) return;
      }
    }
    if (observed_[probe] != int(torque_enabled_)) {
      if (!torque_enabled_) throw std::runtime_error("unexpected torque ON ID " +
                                                    std::to_string(ids_[probe]));
      throw MissingFeedback("unexpected torque OFF ID " + std::to_string(ids_[probe]));
    }
    snapshot_.sampled_monotonic_s = monotonic_seconds();
    std::copy(ticks.begin(), ticks.end(), snapshot_.ticks);
    for (size_t index = 0; index < reading.ma.size(); ++index)
      snapshot_.currents_ma[index] = *reading.ma[index];
    snapshot_.claw_load_permille = claw_load_permille;
    snapshot_.valid = 1;
    read_failures_ = 0;
    if (ids_.size() == 5) update_claw_contact_locked(ticks[4], claw_load_permille);
  }

  void check_feedback(int result, uint8_t error, uint8_t id) const {
    if (transport_failure(result)) {
      throw MissingFeedback("Dynamixel ID " + std::to_string(id) + ": " +
                            packet_->getTxRxResult(result));
    }
    check_result(result, error, id);
  }

  bool over_limit(uint8_t id, const elesim_arm::CurrentReading& reading, bool single_axis = false) {
    const auto current = *reading.ma[id - 1];
    const auto limit = current_limit_ma(id);
    // Record completed scans, hold probes and the exact triggering sample.
    // Never wait for another motor before cutting torque.
    if (id == 4 || single_axis || std::abs(current) > limit) {
      const auto now = std::chrono::steady_clock::now().time_since_epoch();
      const double stamp = std::chrono::duration<double>(now).count();
      current_log_.observe(stamp, reading);
      if (torque_enabled_) current_trace_.observe(stamp, reading);
    }
    if (std::abs(current) <= limit) return false;
    trip_fault_locked("motor current limit exceeded: ID " + std::to_string(id) +
                      " measured " + std::to_string(current) + " mA (limit " +
                      std::to_string(limit) + " mA)");
    return true;
  }

  void begin_hold(const MissingFeedback& error) {
    if (communication_hold_) return;
    theoretical_q_.reset();
    commanded_degrees_.reset();
    last_corrected_q_.reset();
    claw_goal_tick_.reset();
    claw_stall_since_.reset();
    claw_closing_ = claw_contact_hold_ = false;
    snapshot_.valid = 0;
    communication_hold_ = true;
    observed_.fill(-1);
    next_log_.fill(0);
    held_.fill(false);
    unconfirmed_.fill(std::nullopt);
    probe_index_ = 0;
    fault_ = std::string("communication hold: ") + error.what();
    std::cerr << "[robot-arm] " << fault_ << std::endl;
  }

  bool axis_over_limit(size_t index, const AxisFeedback& axis) {
    if (index >= 4) return false;
    elesim_arm::CurrentReading reading;
    if (index == 1) reading.roll_tick = axis.dword(kPresentPosition);
    reading.torque_enabled = observed_[index] == 1;
    reading.ma[index] = static_cast<int32_t>(std::lround(
        static_cast<int16_t>(axis.word(kPresentCurrent)) * kCurrentUnitMa));
    return over_limit(kIds[index], reading, true);
  }

  // One ID per lock acquisition so an emergency stop need not wait for
  // every disconnected servo. Never publish partial data as a coherent pose.
  void probe_hold_axis() {
    const auto index = probe_index_;
    probe_index_ = (index + 1) % ids_.size();
    const auto id = ids_[index];
    const auto prefix = "[robot-arm] hold id=" + std::to_string(id);
    AxisFeedback axis;
    try {
      axis = read_axis(index);
    } catch (const MissingFeedback&) {
      return;
    }
    const auto tick = axis.dword(kPresentPosition);
    if (axis_over_limit(index, axis)) return;
    if (observed_[index] == 0) return;
    limits_[index].check_position(id, static_cast<int32_t>(tick));
    if (!torque_enabled_)
      throw std::runtime_error("unsafe hold feedback ID " + std::to_string(id));
    uint8_t error = 0;
    if (held_[index]) return;
    if (unconfirmed_[index] && unconfirmed_[index] == axis.dword(kGoalPosition)) {
      held_[index] = true;
      std::cerr << prefix << " hold_ack=readback" << std::endl;
      return;
    }
    // Latch once. Following successive samples would allow the arm to sag.
    const int result = packet_->write4ByteTxRx(port_.get(), id, kGoalPosition, tick, &error);
    if (transport_failure(result)) {
      unconfirmed_[index] = tick;
      std::cerr << prefix << " hold_ack=unknown" << std::endl;
      return;
    }
    check_result(result, error, id);
    held_[index] = true;
    std::cerr << prefix << " hold_ack=ok goal=" << tick << std::endl;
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
    if (!fault_.empty() && !communication_hold_) return;
    communication_hold_ = false;
    snapshot_.valid = 0;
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
      if (!opened_) continue;
      if (communication_hold_) {
        try {
          probe_hold_axis();
        } catch (const std::exception& error) {
          trip_fault_locked(error.what());
        }
        continue;
      }
      if (!fault_.empty()) continue;
      const auto now = std::chrono::steady_clock::now();
      const double elapsed_s = std::chrono::duration<double>(now - last_control_at_).count();
      last_control_at_ = now;
      if (now >= next_telemetry) {
        next_telemetry = now +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                telemetry_period);
        try {
          sample_locked();
        } catch (const MissingFeedback& error) {
          snapshot_.valid = 0;
          ++read_failures_;
          // Never continue an energized trajectory across a missing sample.
          if (torque_enabled_ || read_failures_ >= config_.read_failure_limit)
            begin_hold(error);
          continue;
        } catch (const std::exception& error) {
          ++read_failures_;
          trip_fault_locked(error.what());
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
      } catch (const MissingFeedback&) {
        // write_arm_degrees latched the hold while still under this lock.
        continue;
      } catch (const std::exception& error) {
        trip_fault_locked(std::string("local control failed: ") + error.what());
      }
    }
  }

  std::string device_;
  ElesimArmConfig config_;
  std::array<uint16_t, 4> startup_raw_{};
  std::array<std::optional<GainBlock>, 4> motor_gains_{};
  std::array<std::optional<int32_t>, 4> startup_current_ma_{};
  std::array<AxisLimits, 5> limits_{};
  bool manual_profile_verified_ = false;
  int32_t roll_current_limit_ma_ = 0;
  elesim_arm::CurrentTrace<32> current_trace_;
  elesim_arm::CurrentTrace<256> current_log_;
  DiagnosticWindow diagnostics_;
  std::unique_ptr<dynamixel::PortHandler> port_;
  dynamixel::PacketHandler* packet_;
  dynamixel::GroupSyncWrite writer_;
  dynamixel::GroupSyncRead reader_;
  std::vector<uint8_t> ids_ = std::vector<uint8_t>(kIds.begin(), kIds.end());
  std::mutex mutex_;
  std::thread monitor_;
  std::atomic<bool> stop_monitor_{false};
  bool opened_ = false;
  bool torque_enabled_ = false;  // command authorization, never a measurement
  std::array<int32_t, 5> observed_{-1,-1,-1,-1,-1};
  std::array<double, 5> next_log_{};
  size_t diagnostic_index_ = 0;
  bool communication_hold_ = false;
  size_t probe_index_ = 0;
  std::array<bool, 5> held_{};
  std::array<std::optional<uint32_t>, 5> unconfirmed_{};
  std::string fault_;
  int read_failures_ = 0;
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

int elesim_arm_set_motor_gains(void* handle, int32_t id, const int32_t* gains,
                               char* error, size_t size) {
  return guarded([&] { arm(handle).set_motor_gains(id, gains); }, error, size);
}
int elesim_arm_set_startup_current(void* handle, int32_t id, int32_t ma,
                                   char* error, size_t size) {
  return guarded([&] { arm(handle).set_startup_current(id, ma); }, error, size);
}
int elesim_arm_set_motor_tuning(void* handle, int32_t id, const int32_t* pid, int32_t ma,
                                char* error, size_t size) {
  bool rejected = false;
  const int rc = guarded([&] {
    try {
      arm(handle).set_motor_tuning(id, pid, ma);
    } catch (const std::invalid_argument&) {
      rejected = true;
      throw;
    }
  }, error, size);
  return rejected ? -2 : rc;
}
int elesim_arm_set_profile(void* handle, int32_t compliant, char* error, size_t size) {
  bool rejected = false;
  const int rc = guarded([&] {
    try {
      if (compliant != 0 && compliant != 1) throw std::invalid_argument("invalid profile");
      arm(handle).set_arm_profile(compliant != 0);
    } catch (const std::invalid_argument&) {
      rejected = true;
      throw;
    }
  }, error, size);
  return rejected ? -2 : rc;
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
  return elesim_arm_snapshot_with_hold(handle, snapshot, fault, fault_size, nullptr);
}
int elesim_arm_snapshot_with_hold(void* handle, ElesimArmSnapshot* snapshot,
                                  char* fault, size_t fault_size, int32_t* holding) {
  return elesim_arm_snapshot_axes(handle, snapshot, fault, fault_size, holding, nullptr);
}
int elesim_arm_snapshot_axes(void* handle, ElesimArmSnapshot* snapshot, char* fault,
                             size_t fault_size, int32_t* holding, int32_t* torque_by_id) {
  try {
    if (!snapshot) throw std::invalid_argument("missing snapshot output");
    std::string fault_value;
    *snapshot = arm(handle).snapshot(fault_value, holding, torque_by_id);
    copy_error(fault_value, fault, fault_size);
    return 0;
  } catch (const std::exception& error) {
    copy_error(error.what(), fault, fault_size);
    return -1;
  }
}
int elesim_arm_take_current_log(void* handle, char* output, size_t capacity,
                                char* error, size_t size) {
  return guarded([&] {
    if (!output || capacity < 32768) throw std::invalid_argument("current log buffer too small");
    const auto line = arm(handle).take_current_log();
    if (line.size() >= capacity) throw std::length_error("current log line too long");
    std::memcpy(output, line.c_str(), line.size() + 1);
  }, error, size);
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
