/**
 ******************************************************************************
 * @file    wheel_proto.h
 * @brief   Единый протокол командной шины swerve-робота.
 *          ОДИН И ТОТ ЖЕ файл кладётся и в проект F401 (мастер),
 *          и в проект Blue Pill (модуль колеса).
 *          Это гарантирует, что обе стороны кодируют/декодируют кадр
 *          идентично. Менять формат — только здесь и сразу у всех.
 ******************************************************************************
 */
#ifndef WHEEL_PROTO_H
#define WHEEL_PROTO_H

#include <stdint.h>

/* ----- Структура кадра (8 байт, фиксированная длина) -----
 *  [0] SOF        = 0xAA
 *  [1] wheel_id   = 1..4, 0 = broadcast
 *  [2] cmd        = тип команды
 *  [3] angle_hi   \ int16 угол в градусах, big-endian
 *  [4] angle_lo   /
 *  [5] speed_hi   \ int16 скорость в rpm, big-endian
 *  [6] speed_lo   /
 *  [7] crc8       = CRC8/MAXIM по байтам [0..6]
 */

#define WP_SOF            0xAAu   /* маркер начала кадра                */
#define WP_FRAME_LEN      8u      /* полная длина кадра в байтах        */
#define WP_CRC_LEN        7u      /* по скольким байтам считается CRC   */

#define WP_ID_BROADCAST   0u      /* адрес «всем колёсам»               */
#define WP_ID_MIN         1u
#define WP_ID_MAX         4u

/* Команды */
#define WP_CMD_SET        0x01u   /* установить угол + скорость         */
#define WP_CMD_CALIB      0x02u   /* откалибровать центр серво (2048).
                                     поля angle/speed игнорируются.     */

/* Пределы (используются при клампе на модуле) */
#define WP_ANGLE_MIN     (-90)
#define WP_ANGLE_MAX     ( 90)
#define WP_SPEED_MIN     (-330)
#define WP_SPEED_MAX     ( 330)

/* Смещения байт в кадре (для читаемости парсера) */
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
/* Тот же алгоритм, что в вашем DDSM_CRC8 — намеренно, для единообразия. */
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

/* ----- Упаковка кадра в буфер out[8] ----- */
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

/* ----- Проверка CRC принятого кадра ----- */
static inline int WP_CheckCRC(const uint8_t *frame)
{
    return WP_CRC8(frame, WP_CRC_LEN) == frame[WP_OFF_CRC];
}

/* ----- Извлечение полей (после проверки CRC) ----- */
static inline int16_t WP_GetAngle(const uint8_t *frame)
{
    return (int16_t)(((uint16_t)frame[WP_OFF_ANGH] << 8) | frame[WP_OFF_ANGL]);
}
static inline int16_t WP_GetSpeed(const uint8_t *frame)
{
    return (int16_t)(((uint16_t)frame[WP_OFF_SPDH] << 8) | frame[WP_OFF_SPDL]);
}

#endif /* WHEEL_PROTO_H */
