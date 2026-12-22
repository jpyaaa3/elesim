#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace elesim_arm {

// Installed axes in ID order: XM540-W150, W150, W270, W150.
// Use the 11.1 V no-load ratings as ceilings, not predicted tracking speeds.
inline void constrain_arm_profiles(int32_t* profiles, double* motor_deg_s) {
  constexpr std::array<int, 4> rpm{50, 50, 28, 50};
  constexpr double rpm_per_unit = 0.229;
  constexpr double deg_s_per_unit = rpm_per_unit * 6.0;
  for (std::size_t i = 0; i < rpm.size(); ++i) {
    const int model_cap = static_cast<int>(rpm[i] / rpm_per_unit);
    const double units = std::min<double>(model_cap, motor_deg_s[i] / deg_s_per_unit);
    // Register zero requests unlimited velocity. Retain sub-unit software caps.
    profiles[i] = std::min<int>(profiles[i], std::max(1, static_cast<int>(units)));
    motor_deg_s[i] = std::min(motor_deg_s[i], profiles[i] * deg_s_per_unit);
  }
}

// Never catch up a stalled thread with one large physical goal jump.
inline std::array<double, 4> limit_motor_step(
    const std::array<double, 4>& current,
    const std::array<double, 4>& target,
    const double* max_velocity, double elapsed_s) {
  if (!std::isfinite(elapsed_s) || elapsed_s < 0.0)
    throw std::invalid_argument("invalid control interval");
  const double dt = std::min(elapsed_s, 0.02);
  std::array<double, 4> next{};
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(current[i]) || !std::isfinite(target[i]) ||
        !std::isfinite(max_velocity[i]) || max_velocity[i] <= 0.0)
      throw std::invalid_argument("invalid motor slew limit");
    const double step = max_velocity[i] * dt;
    next[i] = std::clamp(target[i], current[i] - step, current[i] + step);
  }
  return next;
}

}  // namespace elesim_arm
