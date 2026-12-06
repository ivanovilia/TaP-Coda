#!/usr/bin/env python3
"""
ROS 2 node for real-time "Coda" wake-word detection (openWakeWord) +
offline English command recognition (Vosk) for the Coda domestic service robot.

Supports:
1. Direct microphone capture (sounddevice or PyAudio) at 16 kHz, 16-bit mono PCM (1280-sample / 80 ms chunks).
2. ROS 2 topic subscription (/audio/raw, std_msgs/msg/Int16MultiArray) when use_microphone=False.

Publishes:
- /koda/wakeword_detected (std_msgs/msg/Bool): True when "Coda" wake word triggers
- /koda/wakeword_score    (std_msgs/msg/Float32): Current confidence score [0.0 .. 1.0]
- /koda/wakeword_event    (std_msgs/msg/String): JSON payload with timestamp, score, and model info
- /koda/voice_command     (std_msgs/msg/String): Recognized English command text after wake word
- /koda/voice_intent      (std_msgs/msg/String): JSON payload with text, parsed intent, reply, action, params, timestamp
- /koda/say               (std_msgs/msg/String): Optional direct TTS reply when publish_say=True
"""

import json
import os
import queue
import time

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Int16MultiArray, String

from openwakeword.model import Model as OpenWakeWordModel
from vosk import Model as VoskModel, SetLogLevel

from koda_wakeword.test_wakeword import (
    create_vosk_recognizer,
    parse_robot_intent_detailed,
    resolve_default_model_path,
    resolve_default_vosk_path,
    strip_wakeword_prefix,
)

SetLogLevel(-1)


class KodaWakeWordNode(Node):
    def __init__(self):
        super().__init__('koda_wakeword_node')

        self.declare_parameter('model_path', '')
        self.declare_parameter('vosk_model_path', '')
        self.declare_parameter('enable_asr', True)
        self.declare_parameter('use_grammar', False)
        self.declare_parameter('command_timeout_sec', 3.0)
        self.declare_parameter('threshold', 0.5)
        self.declare_parameter('cooldown_sec', 2.0)
        self.declare_parameter('sample_rate', 16000)
        self.declare_parameter('chunk_size', 1280)
        self.declare_parameter('use_microphone', True)
        self.declare_parameter('audio_device_index', -1)
        self.declare_parameter('enable_speex_ns', False)
        self.declare_parameter('publish_say', False)

        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        if not model_path:
            model_path = resolve_default_model_path()
        self.model_path = model_path

        vosk_model_path = self.get_parameter('vosk_model_path').get_parameter_value().string_value
        if not vosk_model_path:
            vosk_model_path = resolve_default_vosk_path()
        self.vosk_model_path = vosk_model_path

        self.enable_asr = bool(self.get_parameter('enable_asr').value)
        self.use_grammar = bool(self.get_parameter('use_grammar').value)
        self.command_timeout_sec = float(self.get_parameter('command_timeout_sec').value)
        self.threshold = float(self.get_parameter('threshold').value)
        self.cooldown_sec = float(self.get_parameter('cooldown_sec').value)
        self.sample_rate = int(self.get_parameter('sample_rate').value)
        self.chunk_size = int(self.get_parameter('chunk_size').value)
        self.use_microphone = bool(self.get_parameter('use_microphone').value)
        self.audio_device_index = int(self.get_parameter('audio_device_index').value)
        self.enable_speex_ns = bool(self.get_parameter('enable_speex_ns').value)
        self.publish_say = bool(self.get_parameter('publish_say').value)

        if not os.path.exists(self.model_path):
            self.get_logger().error(f'Wake word model file not found: {self.model_path}')
            raise FileNotFoundError(f'Wake word model not found: {self.model_path}')

        self.get_logger().info(f'Loading openWakeWord model from: {self.model_path}')
        try:
            self.oww_model = OpenWakeWordModel(
                wakeword_models=[self.model_path],
                enable_speex_noise_suppression=self.enable_speex_ns,
                inference_framework='onnx',
            )
        except TypeError:
            self.oww_model = OpenWakeWordModel(
                wakeword_model_paths=[self.model_path],
                enable_speex_noise_suppression=self.enable_speex_ns,
            )

        self.model_key = list(self.oww_model.models.keys())[0]

        self.vosk_rec = None
        if self.enable_asr and os.path.exists(self.vosk_model_path):
            self.get_logger().info(f'Loading Vosk English ASR model from: {self.vosk_model_path}')
            vosk_model = VoskModel(self.vosk_model_path)
            self.vosk_rec = create_vosk_recognizer(vosk_model, self.sample_rate, self.use_grammar)

        self.state = 'WAIT_WAKEWORD'
        self.last_trigger_time = 0.0
        self.listen_start_time = 0.0
        self.last_partial_change_time = 0.0
        self.last_partial_text = ''

        # Publishers
        self.pub_detected = self.create_publisher(Bool, '/koda/wakeword_detected', 10)
        self.pub_score = self.create_publisher(Float32, '/koda/wakeword_score', 10)
        self.pub_event = self.create_publisher(String, '/koda/wakeword_event', 10)
        self.pub_command = self.create_publisher(String, '/koda/voice_command', 10)
        self.pub_intent = self.create_publisher(String, '/koda/voice_intent', 10)
        self.pub_say = self.create_publisher(String, '/koda/say', 10)

        self.audio_queue: queue.Queue = queue.Queue(maxsize=50)
        self.stream = None

        if self.use_microphone:
            self._start_microphone_stream()
            self.timer = self.create_timer(0.02, self._process_audio_queue)
        else:
            self.sub_audio = self.create_subscription(
                Int16MultiArray,
                '/audio/raw',
                self._on_audio_msg,
                10,
            )
            self.get_logger().info('Listening for 16 kHz PCM audio on topic /audio/raw')

        self.get_logger().info(
            f'Coda voice node ready (wakeword="Coda", model="{self.model_key}", threshold={self.threshold:.2f}, '
            f'ASR={"Vosk EN" if self.vosk_rec else "disabled"})'
        )

    def _start_microphone_stream(self):
        device = None if self.audio_device_index < 0 else self.audio_device_index
        try:
            import sounddevice as sd

            def sd_callback(indata, frames, time_info, status):
                pcm16 = np.frombuffer(indata, dtype=np.int16).copy()
                try:
                    self.audio_queue.put_nowait(pcm16)
                except queue.Full:
                    pass

            self.stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                device=device,
                dtype='int16',
                channels=1,
                callback=sd_callback,
            )
            self.stream.start()
            self.get_logger().info('Microphone stream started via sounddevice (16 kHz mono int16)')
            return
        except Exception as sd_err:
            self.get_logger().warn(f'sounddevice unavailable ({sd_err}), falling back to PyAudio...')

        import pyaudio

        pa = pyaudio.PyAudio()

        def pa_callback(in_data, frame_count, time_info, status):
            pcm16 = np.frombuffer(in_data, dtype=np.int16).copy()
            try:
                self.audio_queue.put_nowait(pcm16)
            except queue.Full:
                pass
            return (None, pyaudio.paContinue)

        self.stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            input_device_index=device,
            frames_per_buffer=self.chunk_size,
            stream_callback=pa_callback,
        )
        self.stream.start_stream()
        self.get_logger().info('Microphone stream started via PyAudio (16 kHz mono int16)')

    def _on_audio_msg(self, msg: Int16MultiArray):
        pcm16 = np.asarray(msg.data, dtype=np.int16)
        self._process_pcm16_chunk(pcm16)

    def _process_audio_queue(self):
        while not self.audio_queue.empty():
            pcm16 = self.audio_queue.get_nowait()
            self._process_pcm16_chunk(pcm16)

    def _publish_recognized_command(self, cmd_text: str, now: float):
        res = parse_robot_intent_detailed(cmd_text)

        cmd_msg = String()
        cmd_msg.data = cmd_text
        self.pub_command.publish(cmd_msg)

        intent_msg = String()
        intent_msg.data = json.dumps({
            'text': cmd_text,
            'intent': res.intent,
            'reply': res.reply,
            'action': res.action,
            'params': res.params,
            'timestamp': round(now, 3),
        })
        self.pub_intent.publish(intent_msg)

        if self.publish_say and res.reply:
            say_msg = String()
            say_msg.data = res.reply
            self.pub_say.publish(say_msg)

        self.get_logger().info(f'[COMMAND] "{cmd_text}" -> intent={res.intent} reply="{res.reply}" action={res.action}')

    def _process_pcm16_chunk(self, pcm16: np.ndarray):
        now = time.time()

        if self.state == 'WAIT_WAKEWORD':
            prediction = self.oww_model.predict(pcm16)
            score = float(prediction.get(self.model_key, 0.0))

            score_msg = Float32()
            score_msg.data = score
            self.pub_score.publish(score_msg)

            if score >= self.threshold and (now - self.last_trigger_time) >= self.cooldown_sec:
                self.last_trigger_time = now

                det_msg = Bool()
                det_msg.data = True
                self.pub_detected.publish(det_msg)

                event_msg = String()
                event_msg.data = json.dumps({
                    'wakeword': 'coda',
                    'model': self.model_key,
                    'score': round(score, 4),
                    'threshold': self.threshold,
                    'timestamp': round(now, 3),
                })
                self.pub_event.publish(event_msg)
                self.get_logger().info(f'[WAKEWORD] "Coda" detected! score={score:.3f}')

                if self.vosk_rec is not None:
                    self.vosk_rec.Reset()
                    self.state = 'LISTEN_COMMAND'
                    self.listen_start_time = now
                    self.last_partial_change_time = now
                    self.last_partial_text = ''
                else:
                    self.oww_model.reset()

        elif self.state == 'LISTEN_COMMAND':
            is_final = self.vosk_rec.AcceptWaveform(pcm16.tobytes())
            if is_final:
                res = json.loads(self.vosk_rec.Result())
                cmd_text = strip_wakeword_prefix(res.get('text', ''))
                if cmd_text and cmd_text != '[unk]':
                    self._publish_recognized_command(cmd_text, now)
                    self.oww_model.reset()
                    self.state = 'WAIT_WAKEWORD'
                    return
            else:
                partial_res = json.loads(self.vosk_rec.PartialResult())
                partial = strip_wakeword_prefix(partial_res.get('partial', ''))
                if partial != self.last_partial_text:
                    self.last_partial_text = partial
                    self.last_partial_change_time = now

                if self.last_partial_text and (now - self.last_partial_change_time) >= 0.8:
                    final_res = json.loads(self.vosk_rec.FinalResult())
                    cmd_text = strip_wakeword_prefix(final_res.get('text', '')) or self.last_partial_text
                    if cmd_text and cmd_text != '[unk]':
                        self._publish_recognized_command(cmd_text, now)
                        self.oww_model.reset()
                        self.state = 'WAIT_WAKEWORD'
                        return

            if (now - self.listen_start_time) >= self.command_timeout_sec:
                final_res = json.loads(self.vosk_rec.FinalResult())
                cmd_text = strip_wakeword_prefix(final_res.get('text', '')) or self.last_partial_text
                if cmd_text and cmd_text != '[unk]':
                    self._publish_recognized_command(cmd_text, now)
                else:
                    self.get_logger().info('[COMMAND] Listening timeout (no speech detected), returning to WAIT_WAKEWORD')
                self.oww_model.reset()
                self.state = 'WAIT_WAKEWORD'


def main(args=None):
    rclpy.init(args=args)
    node = KodaWakeWordNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
