#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>

namespace elesim_arm {

// The monitor already reads these four currents. ID 5 reports claw load.
// Recording a sample must not perform I/O, allocate or take a second lock.
template <size_t Capacity>
class CurrentTrace {
 public:
  void observe(double stamp, const std::array<int32_t, 5>& ma, int32_t roll_tick,
               bool torque_enabled) noexcept {
    if (!count_) start_ = stamp;
    auto& sample = recent_[count_ % recent_.size()];
    sample.elapsed_ms = std::llround((stamp - start_) * 1000.);
    sample.roll_tick = roll_tick;
    sample.torque_enabled = torque_enabled;
    for (size_t axis = 0; axis < peak_.size(); ++axis) {
      sample.ma[axis] = ma[axis];
      // Values are signed 16-bit DXL readings scaled by 2.69 mA.
      if (std::abs(ma[axis]) > peak_[axis]) {
        peak_[axis] = std::abs(ma[axis]);
        if (axis == 1) roll_peak_ms_ = sample.elapsed_ms;
      }
    }
    ++count_;
  }

  void reset() noexcept {
    count_ = 0;
    peak_.fill(0);
    roll_peak_ms_ = 0;
  }

  // Format the detached window only on the journal reader. The torque-cycle
  // report keeps its original columns and lifetime across window boundaries.
  std::string format_window(const std::array<int32_t, 4>& limits) const {
    if (!count_) return {};
    std::ostringstream message;
    message << "[robot-arm] current samples=" << count_;
    write_peaks(message);
    message << " limit_ma=";
    for (size_t axis = 0; axis < limits.size(); ++axis)
      message << (axis ? "," : "") << axis + 1 << ":" << limits[axis];
    message << " start_mono_ms=" << std::llround(start_ * 1000.)
            << " omitted=" << count_ - std::min(count_, Capacity);
    write_recent(message, true);
    return message.str();
  }

  // Emit once, after the torque-off writes. A logging failure must not mask
  // the hardware outcome or leak the previous cycle's peaks into a new one.
  void finish() noexcept {
    if (!count_) return;
    try {
      std::ostringstream message;
      message << "[robot-arm] current trace samples=" << count_;
      write_peaks(message);
      write_recent(message, false);
      message << '\n';
      std::cerr << message.str();
    } catch (...) {
      // Diagnostic only.
    }
    reset();
  }

 private:
  void write_peaks(std::ostream& message) const {
    message << " max_abs_ma=";
    for (size_t axis = 0; axis < peak_.size(); ++axis)
      message << (axis ? "," : "") << axis + 1 << ":" << peak_[axis];
    message << " roll_peak_ms=" << roll_peak_ms_;
  }

  void write_recent(std::ostream& message, bool include_torque) const {
    message << " recent(ms,ma1,ma2,ma3,ma4,roll_tick"
            << (include_torque ? ",torque)=" : ")=");
    const size_t first = count_ - std::min(count_, Capacity);
    for (size_t i = first; i < count_; ++i) {
      const auto& sample = recent_[i % Capacity];
      message << (i == first ? "" : "|") << sample.elapsed_ms;
      for (int32_t ma : sample.ma) message << "," << ma;
      message << "," << sample.roll_tick;
      if (include_torque) message << "," << sample.torque_enabled;
    }
  }

  struct Sample {
    int64_t elapsed_ms;
    std::array<int32_t, 4> ma;
    int32_t roll_tick;
    bool torque_enabled;
  };
  std::array<Sample, Capacity> recent_{};
  std::array<int32_t, 4> peak_{};
  size_t count_ = 0;
  int64_t roll_peak_ms_ = 0;
  double start_ = 0.;
};

}  // namespace elesim_arm
