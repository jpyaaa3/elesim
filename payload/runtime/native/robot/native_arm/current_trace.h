#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>

namespace elesim_arm {

// The monitor already reads these four currents. ID 5 reports claw load.
// Recording a sample must not perform I/O, allocate or take a second lock.
class CurrentTrace {
 public:
  void observe(double stamp, const std::array<int32_t, 5>& ma, int32_t roll_tick) noexcept {
    if (!count_) start_ = stamp;
    auto& sample = recent_[count_ % recent_.size()];
    sample.elapsed_ms = std::llround((stamp - start_) * 1000.);
    sample.roll_tick = roll_tick;
    for (size_t axis = 0; axis < peak_.size(); ++axis) {
      sample.ma[axis] = ma[axis];
      // Values are signed 16-bit DXL readings scaled by 2.69 mA.
      if (std::abs(ma[axis]) > peak_[axis]) {
        peak_[axis] = std::abs(ma[axis]);
        if (axis == 1) roll_peak_ms_ = sample.elapsed_ms;
      }
    }
    ++count_;
    if (home_) home_peak_ = std::max(home_peak_, std::abs(ma[1]));
  }

  void home() noexcept { home_ = true; }

  // Emit once, after the torque-off writes. A logging failure must not mask
  // the hardware outcome or leak the previous cycle's peaks into a new one.
  void finish() noexcept {
    if (!count_) return;
    try {
      std::ostringstream message;
      message << "[robot-arm] current trace samples=" << count_ << " max_abs_ma=";
      for (size_t axis = 0; axis < peak_.size(); ++axis)
        message << (axis ? "," : "") << axis + 1 << ":" << peak_[axis];
      if (home_) message << " since_home_roll_max_abs_ma=" << home_peak_;
      message << " roll_peak_ms=" << roll_peak_ms_
              << " recent(ms,ma1,ma2,ma3,ma4,roll_tick)=";
      const size_t first = count_ - std::min(count_, recent_.size());
      for (size_t i = first; i < count_; ++i) {
        const auto& sample = recent_[i % recent_.size()];
        message << (i == first ? "" : "|") << sample.elapsed_ms;
        for (int32_t ma : sample.ma) message << "," << ma;
        message << "," << sample.roll_tick;
      }
      message << '\n';
      std::cerr << message.str();
    } catch (...) {
      // Diagnostic only.
    }
    count_ = 0;
    peak_.fill(0);
    roll_peak_ms_ = 0;
    home_ = false;
    home_peak_ = 0;
  }

 private:
  struct Sample {
    int64_t elapsed_ms;
    std::array<int32_t, 4> ma;
    int32_t roll_tick;
  };
  std::array<Sample, 32> recent_{};
  std::array<int32_t, 4> peak_{};
  size_t count_ = 0;
  int64_t roll_peak_ms_ = 0;
  bool home_ = false;
  int32_t home_peak_ = 0;
  double start_ = 0.;
};

}  // namespace elesim_arm
