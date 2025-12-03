import numpy as np
import tensorflow as tf
from tensorflow import keras
import os
import matplotlib.pyplot as plt
from IPython import display

# Ім'я файлу моделі
MODEL_FILENAME = "deepspeech2_ljspeech.keras"
# Ім'я тестового файлу
TEST_AUDIO_FILE = "test1.wav"

# НАЛАШТУВАННЯ
characters = [x for x in "abcdefghijklmnopqrstuvwxyz'?! "]
char_to_num = keras.layers.StringLookup(vocabulary=characters, oov_token="")
num_to_char = keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)

frame_length = 256
frame_step = 160
fft_length = 384


# ФУНКЦІЇ ДЛЯ РОБОТИ МОДЕЛІ
# Потрібна, щоб Keras міг завантажити модель (Custom Object)
def CTCLoss(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    loss = keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss


def decode_batch_predictions(pred):
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    # Use greedy search.
    results = keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
    # Iterate over the results and get back the text
    output_text = []
    for result in results:
        result = tf.strings.reduce_join(num_to_char(result)).numpy().decode("utf-8")
        output_text.append(result)
    return output_text


# ФУНКЦІЯ ОБРОБКИ ЗОВНІШНЬОГО ФАЙЛУ
def process_external_audio(audio_path):
    """
    Функція для обробки зовнішнього аудіофайлу
    аналогічно до того, як це робилося для навчального набору.
    """
    # 1. Read wav file
    file = tf.io.read_file(audio_path)
    # 2. Decode the wav file
    audio, _ = tf.audio.decode_wav(file)
    audio = tf.squeeze(audio, axis=-1)
    # 3. Change type to float
    audio = tf.cast(audio, tf.float32)

    # 4. Get the spectrogram (Ті самі параметри, що і при навчанні!)
    spectrogram = tf.signal.stft(
        audio, frame_length=frame_length, frame_step=frame_step, fft_length=fft_length
    )
    # 5. Magnitude and power
    spectrogram = tf.abs(spectrogram)
    spectrogram = tf.math.pow(spectrogram, 0.5)

    # 6. Normalization
    means = tf.math.reduce_mean(spectrogram, 1, keepdims=True)
    stddevs = tf.math.reduce_std(spectrogram, 1, keepdims=True)
    spectrogram = (spectrogram - means) / (stddevs + 1e-10)

    # Додаємо виміри для батчу (Model expects: batch_size, time, freq)
    spectrogram = tf.expand_dims(spectrogram, axis=0)

    return spectrogram, audio


# ФУНКЦІЯ ВІЗУАЛІЗАЦІЇ СПЕКТРОГРАМИ ТА ЗВУКОВОЇ ХВИЛІ
def plot_spectrogram_and_waveform(spectrogram, audio, audio_path, output_filename):
    """Візуалізація спектрограми та звукової хвилі."""
    fig = plt.figure(figsize=(8, 5))
    
    # Спектрограма (видалимо нулі для кращого відображення)
    spectrogram_np = spectrogram[0].numpy()  # Беремо перший елемент батчу
    spectrogram_np = np.array([np.trim_zeros(x) for x in np.transpose(spectrogram_np)])
    
    ax = plt.subplot(2, 1, 1)
    ax.imshow(spectrogram_np, vmax=1)
    ax.set_title(f"Spectrogram - {os.path.basename(audio_path)}")
    ax.axis("off")
    
    # Звукова хвиля
    ax = plt.subplot(2, 1, 2)
    audio_np = audio.numpy()
    plt.plot(audio_np)
    ax.set_title("Signal Wave")
    ax.set_xlim(0, len(audio_np))
    
    # Відтворення аудіо
    display.display(display.Audio(np.transpose(audio_np.reshape(-1, 1)), rate=16000))
    
    # Збереження графіка
    plt.tight_layout()
    plt.savefig(output_filename)
    print(f"Графік збережено як {output_filename}")
    plt.show()


# ГОЛОВНИЙ БЛОК ВИКОНАННЯ
def main():
    if os.path.exists(MODEL_FILENAME):
        print(f"Знайдено файл моделі '{MODEL_FILENAME}'. Завантаження...")
        try:
            # Завантаження моделі з custom_objects
            model = keras.models.load_model(MODEL_FILENAME, custom_objects={'CTCLoss': CTCLoss})
            print("Модель успішно завантажено.")

            if os.path.exists(TEST_AUDIO_FILE):
                print(f"Обробка файлу: {TEST_AUDIO_FILE}")
                try:
                    # Обробка
                    processed_spectrogram, audio = process_external_audio(TEST_AUDIO_FILE)

                    # Візуалізація спектрограми
                    print("Візуалізація спектрограми...")
                    plot_spectrogram_and_waveform(
                        processed_spectrogram, 
                        audio, 
                        TEST_AUDIO_FILE,
                        output_filename="test_spectrogram_waveform.png"
                    )

                    # Передбачення
                    pred = model.predict(processed_spectrogram)
                    decoded_text = decode_batch_predictions(pred)[0]

                    print("-" * 50)
                    print(f"Результат розпізнавання: {decoded_text}")
                    print("-" * 50)
                except Exception as e:
                    print(f"Помилка при обробці аудіо: {e}")
            else:
                print(f"Файл {TEST_AUDIO_FILE} не знайдено. Будь ласка, помістіть його в папку зі скриптом.")

        except Exception as e:
            print(f"Помилка при завантаженні моделі: {e}")
    else:
        print(
            f"Файл моделі '{MODEL_FILENAME}' не знайдено.")
        

if __name__ == "__main__":
    main()