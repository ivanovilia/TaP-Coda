/**
 ******************************************************************************
 * @file    wheel_proto.h
 * @brief   Shared command-bus protocol for the legacy swerve robot architecture.
 *          The exact same file is used in both the F401 master project and
 *          the F103 wheel-module project to guarantee identical framing.
 ******************************************************************************
 */
#ifndef WHEEL_PROTO_H
#define WHEEL_PROTO_H

#include <stdint.h>

/* ----- Frame layout (8 bytes, fixed length) -----
 *  [0] SOF        = 0xAA
 *  [1] wheel_id   = 1..4, 0 = broadcast
 *  [2] cmd        = command type
 *  [3] angle_hi   \ int16 steering angle in degrees, big-endian
 *  [4] angle_lo   /
 *  [5] speed_hi   \ int16 wheel speed in rpm, big-endian
 *  [6] speed_lo   /
 *  [7] crc8       = CRC8/MAXIM over bytes [0..6]
 */

#define WP_SOF            0xAAu   /* start-of-frame marker              */
#define WP_FRAME_LEN      8u      /* total frame length in bytes        */
#define WP_CRC_LEN        7u      /* number of bytes covered by CRC     */

#define WP_ID_BROADCAST   0u      /* broadcast address (all wheels)     */
#define WP_ID_MIN         1u
#define WP_ID_MAX         4u

/* Commands */
#define WP_CMD_SET        0x01u   /* set steering angle + drive speed   */
#define WP_CMD_CALIB      0x02u   /* calibrate servo center (2048);
                                     angle/speed fields are ignored     */

/* Limits (clamped on the wheel module) */
#define WP_ANGLE_MIN     (-90)
#define WP_ANGLE_MAX     ( 90)
#define WP_SPEED_MIN     (-330)
#define WP_SPEED_MAX     ( 330)

/* Byte offsets inside a frame */
enum {
    WP_OFF_SOF   = 0,
    WP_OFF_ID    = 1,
    WP_OFF_CMD   = 2,
    WP_OFF_ANGH  = 3,
    WP_OFF_ANGL  = 4,
    WP_OFF_SPDH  = 5,
    WP_OFF_SPDL  = 6,
    WP_OFF_CRC   = 7
};

/* ----- CRC8/MAXIM (reflected, poly 0x8C) ----- */
/* Matches the DDSM_CRC8 polynomial for consistency across buses. */
static inline uint8_t WP_CRC8(const uint8_t *data, uint8_t len)
{
    uint8_t crc = 0x00;
    for (uint8_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8; b++) {
            if (crc & 0x01)
                crc = (uint8_t)((crc >> 1) ^ 0x8C);
            else
                crc >>= 1;
        }
    }
    return crc;
}

/* ----- Pack frame into out[8] ----- */
static inline void WP_Pack(uint8_t *out, uint8_t id, uint8_t cmd,
                           int16_t angle, int16_t speed)
{
    out[WP_OFF_SOF]  = WP_SOF;
    out[WP_OFF_ID]   = id;
    out[WP_OFF_CMD]  = cmd;
    out[WP_OFF_ANGH] = (uint8_t)((angle >> 8) & 0xFF);
    out[WP_OFF_ANGL] = (uint8_t)( angle       & 0xFF);
    out[WP_OFF_SPDH] = (uint8_t)((speed >> 8) & 0xFF);
    out[WP_OFF_SPDL] = (uint8_t)( speed       & 0xFF);
    out[WP_OFF_CRC]  = WP_CRC8(out, WP_CRC_LEN);
}

/* ----- Verify CRC of a received frame ----- */
static inline int WP_CheckCRC(const uint8_t *frame)
{
    return WP_CRC8(frame, WP_CRC_LEN) == frame[WP_OFF_CRC];
}

/* ----- Unpack fields (after CRC check) ----- */
static inline int16_t WP_GetAngle(const uint8_t *frame)
{
    return (int16_t)(((uint16_t)frame[WP_OFF_ANGH] << 8) | frame[WP_OFF_ANGL]);
}
static inline int16_t WP_GetSpeed(const uint8_t *frame)
{
    return (int16_t)(((uint16_t)frame[WP_OFF_SPDH] << 8) | frame[WP_OFF_SPDL]);
}

#endif /* WHEEL_PROTO_H */
