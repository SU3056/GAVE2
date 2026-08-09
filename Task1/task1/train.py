import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / 'SeqNet-master'))

# Must set cuDNN path BEFORE importing tensorflow
_env_lib = os.path.join(os.path.dirname(os.path.dirname(os.__file__)), 'lib')
if os.path.isdir(_env_lib):
    os.environ['LD_LIBRARY_PATH'] = _env_lib + ':' + os.environ.get('LD_LIBRARY_PATH', '')

from datetime import datetime
import tensorflow as tf
import keras.backend as K
from keras.callbacks import TensorBoard, ModelCheckpoint
from keras.layers import ReLU

from utils import define_model, prepare_dataset


def train(iteration=3, DATASET='NEW_DATA', crop_size=128, need_au=True, ACTIVATION='ReLU', dropout=0.1,
          batch_size=16, repeat=4, minimum_kernel=32, epochs=100, lr=5e-5,
          init_weights=None, model_tag='Finetune_TotalAll',
          alpha=0.6, beta=0.25, gamma=0.15):
    """
    Finetune with L_total = α L_BCE + β L_Dice + γ L_Topology on ALL heads.
    """
    K.clear_session()
    model_name = f"{model_tag}_a{alpha}_b{beta}_g{gamma}_Iteration_{iteration}_cropsize_{crop_size}_epochs_{epochs}"
    print(f"Task: {model_name} | dataset: {DATASET} | lr={lr}")
    print(f"L_total = {alpha} L_BCE + {beta} L_Dice + {gamma} L_Topology  (all heads)")

    prepare_dataset.prepareDataset(DATASET)

    activation = globals()[ACTIVATION]
    model = define_model.get_unet(
        minimum_kernel=minimum_kernel, do=dropout, activation=activation, iteration=iteration,
        alpha=alpha, beta=beta, gamma=gamma,
    )

    if init_weights is None:
        candidates = [
            f"trained_model/{DATASET}/Finetune_Total_a{alpha}_b{beta}_g{gamma}_Iteration_{iteration}_cropsize_{crop_size}.hdf5",
            f"trained_model/{DATASET}/Finetune_BCE_Iteration_{iteration}_cropsize_{crop_size}_epochs_100.hdf5",
            f"trained_model/{DATASET}/Finetune_Iteration_{iteration}_cropsize_{crop_size}_epochs_100.hdf5",
        ]
        init_weights = next((p for p in candidates if os.path.exists(p)), None)

    if init_weights and os.path.exists(init_weights):
        print(f"Loading init weights: {init_weights}")
        model.load_weights(init_weights)
    else:
        print("WARNING: no init weights found — training from scratch")

    K.set_value(model.optimizer.lr, lr)
    print(f"LR set to {K.get_value(model.optimizer.lr)}")

    os.makedirs(f"trained_model/{DATASET}/", exist_ok=True)
    os.makedirs(f"logs/{DATASET}/", exist_ok=True)

    date_time = datetime.now().strftime("%Y-%m-%d---%H-%M-%S")
    tensorboard = TensorBoard(
        log_dir=f"logs/{DATASET}/{model_name}---{date_time}",
        histogram_freq=0,
        write_graph=True,
        write_images=True,
        update_freq='epoch'
    )

    save_path = f"trained_model/{DATASET}/{model_name}.hdf5"
    checkpoint = ModelCheckpoint(
        save_path, monitor='seg_final_out_loss', verbose=1, save_best_only=True, mode='min'
    )

    data_generator = define_model.Generator(batch_size, repeat, DATASET)
    steps_per_epoch = 100 * data_generator.n // batch_size

    print("Start L_total (all heads) finetune...")
    model.fit(
        data_generator.gen(au=need_au, crop_size=crop_size, iteration=iteration),
        epochs=epochs,
        verbose=1,
        steps_per_epoch=steps_per_epoch,
        use_multiprocessing=False,
        workers=1,
        callbacks=[tensorboard, checkpoint]
    )
    print(f"Best weights saved to: {save_path}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU memory growth on, {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(e)
    else:
        print("WARNING: no GPU visible")

    # L_total on all iterative heads; continue from TotalAll with slightly stronger topology
    train(
        DATASET='NEW_DATA', batch_size=16, iteration=3, epochs=40, crop_size=128, lr=3e-5,
        alpha=0.55, beta=0.25, gamma=0.20,
        model_tag='Finetune_TotalAll_g020',
        init_weights='trained_model/NEW_DATA/Finetune_TotalAll_a0.6_b0.25_g0.15_Iteration_3_cropsize_128_epochs_100.hdf5',
    )
