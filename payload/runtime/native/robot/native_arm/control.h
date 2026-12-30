#pragma once

#include <cstddef>
#include <cstdint>

// Stable C boundary used by the Robot DDS process. All motor I/O and the
// correction hook remain in native code; no Python callback runs in the loop.
extern "C" {

struct ElesimArmConfig {
  int32_t baudrate;
  int32_t motor_direction[4];
  int32_t profile_velocity[5];
  int32_t profile_acceleration[5];
  int32_t current_limit_ma;
  int32_t claw_contact_load_permille;
  int32_t claw_stall_position_ticks;
  int32_t read_failure_limit;
  double monitor_period_s;
  double claw_contact_stall_s;
  double linear_motor_limit_deg;
  double q_min[4];
  double q_max[4];
  double motor_min_deg[4];
  double motor_max_deg[4];
  double max_motor_velocity_deg_s[4];
};

struct ElesimArmSnapshot {
  double sampled_monotonic_s;
  int32_t ticks[5];
  int32_t currents_ma[5];
  int32_t claw_load_permille;
  int32_t torque_enabled;
  int32_t read_failures;
  int32_t valid;
  char model_id[65];
  int32_t model_version;
  int32_t imu_valid;
};

struct ElesimArmNode {
  int32_t op;
  int32_t a;
  int32_t b;
  double value;
};

struct ElesimArmProgram {
  int32_t count;
  ElesimArmNode nodes[64];
  int32_t outputs[4];
};

struct ElesimImuSample {
  double rpy[3];
  double sampled_monotonic_s;
};

void* elesim_arm_create(const char* device, const ElesimArmConfig* config,
                        char* error, size_t error_size);
int elesim_arm_abi_version();
int elesim_arm_open(void* handle, char* error, size_t error_size);
// Startup settings. Configure only while the bus is closed.
// Five values in XM540 register order: velocity I/P, position D/I/P.
int elesim_arm_set_motor_gains(void* handle, int32_t id, const int32_t* gains,
                               char* error, size_t size);
int elesim_arm_set_startup_current(void* handle, int32_t id, int32_t ma,
                                   char* error, size_t size);
// Four energized XM540s. 0 restores startup settings, 1 selects compliance.
int elesim_arm_set_profile(void* handle, int32_t compliant, char* error, size_t size);
// One energized XM540. pid is P,I,D or nullptr. ma = -1 leaves current unchanged.
// Returns -2 on rejected arguments before any writes, -1 on hardware/state failure.
int elesim_arm_set_motor_tuning(void* handle, int32_t id, const int32_t* pid, int32_t ma,
                                char* error, size_t size);
int elesim_arm_set_claw_enabled(void* handle, int32_t enabled,
                                char* error, size_t error_size);
int elesim_arm_set_roll_current_limit_ma(void* handle, int32_t limit,
                                         char* error, size_t error_size);
int elesim_arm_manual_q(void* handle, const double* q,
                        char* error, size_t error_size);
int elesim_arm_enqueue(void* handle, const double* q, int32_t index, int32_t count,
                       int32_t period_us, char* error, size_t size);
// A chunk contains rows consecutive four-axis q vectors. Upload cannot move
// the arm. Only a complete path can be started, once, on the local clock.
int elesim_arm_load_path(void* handle, const double* points, int32_t rows, int32_t offset,
                         int32_t count, int32_t period_us, char* error, size_t size);
int elesim_arm_start_path(void* handle, char* error, size_t size);
int elesim_arm_keepalive_path(void* handle, char* error, size_t size);
int elesim_arm_discard_path(void* handle, char* error, size_t size);
int elesim_arm_consumed(void* handle);
int elesim_arm_command_q(void* handle, const double* q,
                         char* error, size_t error_size);
int elesim_arm_select_model(void* handle, const char* model_id, int32_t version,
                            const ElesimArmProgram* program,
                            char* error, size_t error_size);
int elesim_arm_submit_imu(void* handle, const ElesimImuSample* sample,
                          char* error, size_t error_size);
int elesim_arm_command_claw(void* handle, double degrees,
                            char* error, size_t error_size);
int elesim_arm_torque_on(void* handle, char* error, size_t error_size);
int elesim_arm_torque_off(void* handle, char* error, size_t error_size);
int elesim_arm_safe_hold(void* handle, char* error, size_t error_size);
int elesim_arm_clear_fault(void* handle, char* error, size_t error_size);
int elesim_arm_reboot_faulted_motor(void* handle, int32_t* motor_id,
                                    char* error, size_t error_size);
int elesim_arm_snapshot(void* handle, ElesimArmSnapshot* snapshot,
                        char* fault, size_t fault_size);
int elesim_arm_snapshot_with_hold(void* handle, ElesimArmSnapshot* snapshot,
                                  char* fault, size_t fault_size, int32_t* holding);
// Five entries in ID order, -1 unknown, 0 off, 1 on.
int elesim_arm_snapshot_axes(void* handle, ElesimArmSnapshot* snapshot, char* fault,
                             size_t fault_size, int32_t* holding, int32_t* torque_by_id);
// Drain current samples for the journal. Output requires at least 32 KiB.
int elesim_arm_take_current_log(void* handle, char* output, size_t capacity,
                                char* error, size_t size);
int elesim_arm_close(void* handle, char* error, size_t error_size);
void elesim_arm_destroy(void* handle);

// Pure conversion probe used to check parity with the existing wire mapping.
int elesim_arm_map_q(const ElesimArmConfig* config, const double* q,
                     double* motor_degrees);
int elesim_arm_eval_model(const ElesimArmProgram* program, const double* q,
                          const double* imu_rpy, int32_t imu_valid,
                          double* corrected_q);

}
