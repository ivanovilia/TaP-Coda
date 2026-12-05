/**
 ******************************************************************************
 * @file    swerve_proto_v2.h
 * @brief   PC <-> swerve_base_f401 protocol v2 (one STM32 for all 4 modules).
 *          Must stay byte-identical with robocup-ros2
 *          src/household_base/household_base/wheel_proto.py (v2 section).
 *
 *  Frame: [0]=0xA5 [1]=0x5A [2]=type [3]=len N [4..4+N-1]=payload [4+N]=crc8
 *         crc8 = CRC-8/MAXIM (reflected, poly 0x8C, init 0) over type,len,payload
 *         multi-byte fields little-endian. Module order: FL, FR, RL, RR (index 0..3,
 *         DDSM115 ID and ST3215 ID = index + 1).
 ******************************************************************************
 */
#ifndef SWERVE_PROTO_V2_H
#define SWERVE_PROTO_V2_H

#include <stdint.h>

#define SP_SOF0           0xA5u
#define SP_SOF1           0x5Au
#define SP_MAX_PAYLOAD    64u
#define SP_N_MODULES      4u

/* PC -> MCU */
#define SP_DRIVE          0x01u  /* seq u8, flags u8, 4 x {steer i16 [0.01 deg], speed i16 [0.1 rpm]} */
#define SP_STOP           0x02u  /* (empty): speeds 0 + brake                                         */
#define SP_CALIB_STEER    0x03u  /* mask u8: ST3215 "current position = centre (2048)"                */
#define SP_CONFIG         0x04u  /* watchdog_ms u16, steer_speed u16 (0 = max), ddsm_accel u8           */
#define SP_PING           0x05u  /* token u8 -> PONG                                                  */
#define SP_SET_DDSM_ID    0x06u  /* new_id u8 - ONLY ONE DDSM115 may be connected!                     */
#define SP_SET_SERVO_ID   0x07u  /* old_id u8, new_id u8                                              */
/* MCU -> PC */
#define SP_STATE          0x81u  /* seq u8, t_ms u32, status u8, 4 x module (10 bytes) = 46 bytes      */
#define SP_PONG           0x82u  /* token u8, fw_version u8                                           */
#define SP_TEXT           0x83u  /* ascii log line                                                    */

#define SP_FLAG_BRAKE     0x01u

#define SP_ST_WATCHDOG       0x01u
#define SP_ST_BRAKE          0x02u
#define SP_ST_DDSM_TIMEOUT   0x04u
#define SP_ST_SERVO_TIMEOUT  0x08u

#define SP_MOD_DDSM_OK    0x01u
#define SP_MOD_SERVO_OK   0x02u

#define SP_FW_VERSION     2u
#define SP_STATE_LEN      46u

#pragma pack(push, 1)
typedef struct {
    uint16_t steer_raw;   /* ST3215 present position 0..4095, 0xFFFF = no answer */
    uint16_t wheel_pos;   /* DDSM115 position 0..32767 (one revolution)          */
    int16_t  wheel_rpm;   /* DDSM115 velocity, rpm                               */
    int16_t  current_raw; /* DDSM115 torque current, -32767..32767 = -8..8 A     */
    uint8_t  ddsm_err;
    uint8_t  flags;       /* SP_MOD_*                                            */
} sp_module_t;

typedef struct {
    uint8_t     seq;
    uint32_t    t_ms;
    uint8_t     status;
    sp_module_t mod[SP_N_MODULES];
} sp_state_t;
#pragma pack(pop)

_Static_assert(sizeof(sp_module_t) == 10, "module feedback must be 10 bytes");
_Static_assert(sizeof(sp_state_t) == SP_STATE_LEN, "STATE payload must be 46 bytes");

static inline uint8_t SP_CRC8(const uint8_t *data, uint16_t len)
{
    uint8_t crc = 0x00;
    for (uint16_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8; b++)
            crc = (crc & 0x01) ? (uint8_t)((crc >> 1) ^ 0x8C) : (uint8_t)(crc >> 1);
    }
    return crc;
}

/* Builds a frame into out (needs 5 + len bytes); returns its length. */
static inline uint16_t SP_Pack(uint8_t *out, uint8_t type, const uint8_t *payload, uint8_t len)
{
    out[0] = SP_SOF0;
    out[1] = SP_SOF1;
    out[2] = type;
    out[3] = len;
    for (uint8_t i = 0; i < len; i++) out[4 + i] = payload[i];
    out[4 + len] = SP_CRC8(&out[2], (uint16_t)(len + 2));
    return (uint16_t)(len + 5);
}

#endif /* SWERVE_PROTO_V2_H */
