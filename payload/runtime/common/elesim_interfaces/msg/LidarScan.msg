# sensor.lidar.v1. Sensor coordinates in metres, never a world pose.
uint32 MAX_POINTS=65536
elesim_interfaces/PeerRef source
uint64 scan_sequence
builtin_interfaces/Time capture_time
float64 raw_time_s
string<=32 clock_kind
float64 uncertainty_s
string<=128 calibration_id
float64[16] body_from_lidar
bool deskewed
# Interleaved xyz. Optional offset per point from capture_time.
float32[<=196608] xyz_m
float32[<=65536] point_time_s
