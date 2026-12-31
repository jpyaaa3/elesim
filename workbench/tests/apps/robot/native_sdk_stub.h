#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <string>

// Register-backed SDK double: the production controller runs unchanged and
// no serial port or physical device can be opened by this test library.
#define COMM_SUCCESS 0
#define COMM_RX_FAIL -1002
#define COMM_TX_FAIL -1001
#define COMM_RX_TIMEOUT -3001
#define COMM_RX_CORRUPT -3002
namespace dynamixel {
inline std::atomic<int> gain_failure{0};
inline std::atomic<int> ignored_write_address{-1};
inline std::atomic<int> roll_preload_changes{0};
inline std::atomic<int> current_at_live_pid_write{-1};
inline std::array<std::atomic<int>, 6> current_at_enable{};
inline std::atomic<int> torque_enables{0};
inline std::atomic<bool> fail_tx{false};
inline std::atomic<int> missing_id{0};
inline std::atomic<int> single_overrun_id{0};
inline std::array<std::array<std::atomic<uint32_t>, 256>, 6> registers{};
inline std::array<std::atomic<uint8_t>, 6> hardware_errors{};
inline std::array<std::atomic<int>, 6> reboot_count{};
inline std::array<std::atomic<uint32_t>, 6> goal_at_reboot{};
inline std::atomic<int> enabled_before_hold{0};
class PortHandler {
 public:
  static PortHandler* getPortHandler(const char*) { return new PortHandler; }
  bool openPort() { return true; }
  bool setBaudRate(int) { return true; }
  void closePort() {}
};
class PacketHandler {
 public:
  static PacketHandler* getPacketHandler(double) { static PacketHandler value; return &value; }
  const char* getTxRxResult(int) { return "stub"; }
  const char* getRxPacketError(uint8_t error) {
    return (error & 0x80) ? "[RxPacketError] Hardware error occurred. Check the error at Control Table (Hardware Error Status)!" : "stub";
  }
  int ping(PortHandler*, uint8_t, uint16_t* model, uint8_t* error) {
    *model = 1060; *error = 0; return 0;
  }
  int reboot(PortHandler*, uint8_t id, uint8_t* error) {
    goal_at_reboot[id] = registers[id][116].load();
    *error = 0; ++reboot_count[id]; hardware_errors[id] = 0;
    registers[id][64] = 1;  // Model the shutdown-recovery torque restoration.
    return 0;
  }
  int write1ByteTxRx(PortHandler*, uint8_t id, uint16_t address, uint8_t value, uint8_t* error) {
    *error = hardware_errors[id].load() ? 0x80 : 0;
    if (id == 4 && ignored_write_address == address) return COMM_SUCCESS;
    if (address == 11) {
      if (registers[id][64] || (id == 5 && value != 3)) return COMM_TX_FAIL;
      if (registers[id][11] != value) {
        registers[id][108] = 0;
        registers[id][112] = 0;
        registers[id][102] = registers[id][38].load();
      }
    }
    if (address == 64 && value == 1) {
      ++torque_enables;
      current_at_enable[id] = registers[id][102].load();
      if (registers[id][116] != registers[id][132]) enabled_before_hold = 1;
    }
    registers[id][address] = value;
    return 0;
  }
  int write2ByteTxRx(PortHandler*, uint8_t id, uint16_t address, uint16_t value, uint8_t* error) {
    if (missing_id == id) return COMM_RX_TIMEOUT;
    if (id > 4 || address != 102 || registers[id][11] != 5 || value > registers[id][38])
      return COMM_TX_FAIL;
    *error = hardware_errors[id].load() ? 0x80 : 0;
    if (id == 4 && ignored_write_address == address) return COMM_SUCCESS;
    registers[id][address] = value;
    return 0;
  }
  int write4ByteTxRx(PortHandler*, uint8_t id, uint16_t address, uint32_t value, uint8_t* error) {
    *error = hardware_errors[id].load() ? 0x80 : 0;
    if (id == 4 && ignored_write_address == address) return COMM_SUCCESS;
    if (id == 2 && address == 116 && !registers[id][64] && roll_preload_changes > 0) {
      --roll_preload_changes;
      registers[id][132] = ++value;
    }
    registers[id][address] = value;
    return 0;
  }
  int writeTxRx(PortHandler*, uint8_t id, uint16_t start, uint16_t length, uint8_t* data, uint8_t* error) {
    if (missing_id == id) return COMM_RX_TIMEOUT;
    if (id > 4 || registers[id][11] != 5) return COMM_TX_FAIL;
    if (registers[id][64]) {
      if (start != 80 || length != 6) return COMM_TX_FAIL;
      current_at_live_pid_write = registers[id][102].load();
    } else if (start != 76 || length != 10) {
      return COMM_TX_FAIL;
    }
    if (id == 4 && gain_failure == 1) return COMM_TX_FAIL;
    *error = hardware_errors[id].load() ? 0x80 : 0;
    for (int i = 0; i < length; i += 2)
      registers[id][start+i] = data[i] | (data[i+1] << 8);
    return 0;
  }
  uint8_t next_id = 1, last_id = 0;
  int syncReadTx(PortHandler*, uint16_t start, uint16_t length, uint8_t*, uint16_t count) {
    next_id = 1;
    last_id = count;
    return start == 64 && length == 83 ? COMM_SUCCESS : COMM_TX_FAIL;
  }
  int rxPacket(PortHandler* port, uint8_t* reply) {
    if (next_id == missing_id) ++next_id;
    if (next_id > last_id) return COMM_RX_TIMEOUT;
    const auto id = next_id++;
    reply[4] = id;
    reply[5] = 87;
    reply[7] = 0x55;
    const int rc = readTxRx(port, id, 64, 83, reply + 9, reply + 8);
    if (single_overrun_id == id) {
      reply[9+132-64] = 0;
      reply[9+133-64] = 16;
      single_overrun_id = 0;
    }
    return rc;
  }
  int readTxRx(PortHandler*, uint8_t id, uint16_t start, uint16_t length, uint8_t* data, uint8_t* error) {
    if (missing_id == id) return COMM_RX_TIMEOUT;
    *error = hardware_errors[id] ? 0x80 : 0;
    if ((start == 76 && length == 10) || (start == 80 && length == 6)) {
      if (id == 4 && gain_failure == 2) return COMM_RX_TIMEOUT;
      for (int i = 0; i < length; i += 2) {
        const auto value = registers[id][start+i].load();
        data[i] = value;
        data[i+1] = value >> 8;
      }
      if (id == 4 && gain_failure == 3) data[length - 1] ^= 1;
      return 0;
    }
    if (start != 64) return COMM_RX_FAIL;
    for (int address : {64, 70, 76, 78, 80, 82, 84, 102, 116, 120, 126, 132, 144, 146}) {
      uint32_t value = registers[id][address];
      for (int i = 0; i < 4 && address+i < start+length; ++i)
        data[address-start+i] = value >> (8*i);
    }
    return 0;
  }
  int read2ByteTxRx(PortHandler*, uint8_t id, uint16_t address, uint16_t* value, uint8_t* error) {
    if (missing_id == id) return COMM_RX_TIMEOUT;
    *error = hardware_errors[id].load() ? 0x80 : 0; *value = static_cast<uint16_t>(registers[id][address]); return 0;
  }
  int read1ByteTxRx(PortHandler*, uint8_t id, uint16_t address, uint8_t* value, uint8_t* error) {
    if (missing_id == id) return COMM_RX_TIMEOUT;
    *error = hardware_errors[id].load() ? 0x80 : 0;
    *value = static_cast<uint8_t>(registers[id][address]); return 0;
  }
  int read4ByteTxRx(PortHandler*, uint8_t id, uint16_t address, uint32_t* value, uint8_t* error) {
    *error = hardware_errors[id].load() ? 0x80 : 0;
    *value = registers[id][address]; return 0;
  }
};
class GroupSyncRead {
 public:
  GroupSyncRead(PortHandler*, PacketHandler*, int, int) {}
  void clearParam() {}
  bool addParam(uint8_t) { return true; }
  int txRxPacket() { return missing_id ? COMM_RX_TIMEOUT : 0; }
  bool isAvailable(uint8_t, int, int) { return true; }
  uint32_t getData(uint8_t id, int address, int) {
    if (single_overrun_id == id && address == 132) {
      single_overrun_id = 0;
      return 4096;
    }
    return registers[id][address];
  }
};
inline std::atomic<int> arm_writes{0};
class GroupSyncWrite {
  std::map<uint8_t, uint32_t> pending;
 public:
  GroupSyncWrite(PortHandler*, PacketHandler*, int, int) {}
  void clearParam() { pending.clear(); }
  bool addParam(uint8_t id, uint8_t* value) {
    pending[id] = uint32_t(value[0]) | uint32_t(value[1]) << 8 |
                  uint32_t(value[2]) << 16 | uint32_t(value[3]) << 24;
    return true;
  }
  int txPacket() {
    if (fail_tx.exchange(false)) return COMM_TX_FAIL;
    ++arm_writes;
    for (auto item : pending) registers[item.first][116] = item.second;
    return 0;
  }
};
}  // namespace dynamixel
