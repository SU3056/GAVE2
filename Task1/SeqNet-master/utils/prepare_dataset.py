import h5py
import numpy as np
import os.path
from PIL import Image
from glob import glob
from skimage.transform import resize

raw_training_x_path = './data/NEW_DATA/training/images/*.png'
raw_training_y_path= './data/NEW_DATA/training/av/*.png'

raw_data_path = [raw_training_x_path, raw_training_y_path]

HDF5_data_path = './data/HDF5/'

DESIRED_DATA_SHAPE = [576, 576]


def isHDF5exists(raw_data_path, HDF5_data_path):
    for raw in raw_data_path:
        if not raw:
            continue

        raw_splited = raw.split('/')
        HDF5 = ''.join([HDF5_data_path, '/'.join(raw_splited[2:-1]), '/*.hdf5'])

        if len(glob(HDF5)) == 0:
            return False

    return True


def read_input(path):
    x = np.array(Image.open(path)) / 255.
    if x.shape[-1] == 3:
        return x
    else:
        return x[..., np.newaxis]


def read_input_av_label(path, need_one_hot=False):
    global DESIRED_DATA_SHAPE

    # 使用 .convert('RGB') 强制转为3通道，防止意外读入带有透明通道的 PNG 报错
    x = Image.open(path).convert('RGB')
    x = np.array(x) / 255.
    x = resize(x, DESIRED_DATA_SHAPE)

    # 提取各个通道大于 0.5 的布尔掩码 (Numpy 矩阵化运算，速度极快)
    mask_red = x[:, :, 0] > 0.5  # 红色通道掩码
    mask_green = x[:, :, 1] > 0.5  # 绿色通道掩码
    mask_blue = x[:, :, 2] > 0.5  # 蓝色通道掩码

    # 只要有任何颜色，就是全血管 (Whole Blood Vessel)
    mask_any = mask_red | mask_green | mask_blue

    # 初始化输出矩阵
    new_x_whole = mask_any.astype(np.float32)
    new_x_cross = mask_green.astype(np.float32)

    # 动脉 (Artery): 包含纯红色区域 + 绿色的重叠区域
    new_x_a = (mask_red | mask_green).astype(np.float32)

    # 静脉 (Vein): 包含纯蓝色区域 + 绿色的重叠区域
    new_x_v = (mask_blue | mask_green).astype(np.float32)

    # 暂无未知类别，填充全0
    new_x_unknown = np.zeros(DESIRED_DATA_SHAPE, dtype=np.float32)

    # One-hot 编码 (主要用于数据增强模块，3个通道分别代表: 背景、动脉、静脉)
    new_x_onehot = np.zeros((DESIRED_DATA_SHAPE[0], DESIRED_DATA_SHAPE[1], 3), dtype=np.float32)
    new_x_onehot[~mask_any] = [1.0, 0.0, 0.0]  # 背景
    new_x_onehot[mask_red | mask_green] = [0.0, 1.0, 0.0]  # 优先分配给动脉
    new_x_onehot[(mask_blue) & ~(mask_red | mask_green)] = [0.0, 0.0, 1.0]  # 剩余的分配给静脉

    # 增加末尾的通道维度，适配 Keras 网络输入 [H, W, 1]
    new_x_whole = new_x_whole[..., np.newaxis]
    new_x_a = new_x_a[..., np.newaxis]
    new_x_v = new_x_v[..., np.newaxis]
    new_x_cross = new_x_cross[..., np.newaxis]
    new_x_unknown = new_x_unknown[..., np.newaxis]

    if not need_one_hot:
        # 这个返回顺序与 Generator 里的索引 ([:,2] 和 [:,3]) 严格对应
        return [new_x_whole, new_x_cross, new_x_a, new_x_v, new_x_unknown]
    else:
        return [new_x_onehot]


def preprocessData(data_path, dataset, need_one_hot=False):
    global DESIRED_DATA_SHAPE

    data_path = list(sorted(glob(data_path)))

    if data_path[0].find('mask') > 0:
        return np.array([read_input(image_path) for image_path in data_path])
    elif data_path[0].find('/av/') > 0 or data_path[0].find('/arteries-and-veins/') > 0 :
        return np.array([read_input_av_label(image_path, need_one_hot) for image_path in data_path])
    else:
        return np.array([resize(read_input(image_path), DESIRED_DATA_SHAPE) for image_path in data_path])


def createHDF5(data, HDF5_data_path, one_hot=False):
    try:
        os.makedirs(HDF5_data_path, exist_ok=True)
    except:
        pass
    if not one_hot:
        f = h5py.File(HDF5_data_path + 'data.hdf5', 'w')
    else:
        f = h5py.File(HDF5_data_path + 'data_onehot.hdf5', 'w')
    f.create_dataset('data', data=data)
    return


def prepareDataset(dataset):
    global raw_data_path, HDF5_data_path
    global DESIRED_DATA_SHAPE

    
    if isHDF5exists(raw_data_path, HDF5_data_path):
        return

    for raw in raw_data_path:
        if not raw:
            continue

        raw_splited = raw.split('/')
        HDF5 = ''.join([HDF5_data_path, '/'.join(raw_splited[2:-1]), '/'])

        preprocessed = preprocessData(raw, dataset)
        createHDF5(preprocessed, HDF5)

        if raw.find('/av/') > 0 or raw.find('/arteries-and-veins/') > 0:
            raw_splited = raw.split('/')
            HDF5 = ''.join([HDF5_data_path, '/'.join(raw_splited[2:-1]), '/'])

            preprocessed = preprocessData(raw, dataset, need_one_hot=True)
            createHDF5(preprocessed, HDF5, one_hot=True)


def getTrainingData(XorY, dataset, need_one_hot=False):
    global HDF5_data_path

    raw_training_x_path, raw_training_y_path = raw_data_path[:2]

    if XorY == 0:
        raw_splited = raw_training_x_path.split('/')
    else:
        raw_splited = raw_training_y_path.split('/')

    if not need_one_hot:
        data_path = ''.join([HDF5_data_path, dataset, '/', '/'.join(raw_splited[3:-1]), '/data.hdf5'])
    else:
        data_path = ''.join([HDF5_data_path, dataset, '/', '/'.join(raw_splited[3:-1]), '/data_onehot.hdf5'])
    f = h5py.File(data_path, 'r')
    data = f['data']

    return data


def getTestData(XorYorMask, dataset, need_one_hot=False):
    global HDF5_data_path
    
    raw_test_x_path, raw_test_y_path = raw_data_path[2:]

    if XorYorMask == 0:
        raw_splited = raw_test_x_path.split('/')
    elif XorYorMask == 1:
        raw_splited = raw_test_y_path.split('/')
    else:
        if not raw_test_mask_path:
            return None
        raw_splited = raw_test_mask_path.split('/')

    if not need_one_hot:
        data_path = ''.join([HDF5_data_path, dataset, '/', '/'.join(raw_splited[3:-1]), '/data.hdf5'])
    else:
        data_path = ''.join([HDF5_data_path, dataset, '/', '/'.join(raw_splited[3:-1]), '/data_onehot.hdf5'])
    f = h5py.File(data_path, 'r')
    data = f['data']

    return data