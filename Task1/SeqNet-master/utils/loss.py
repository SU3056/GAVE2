import tensorflow as tf


def soft_erode(img):
    """
    使用最大池化的反向操作来实现形态学的软腐蚀 (Soft Erosion)
    """
    paddings = tf.constant([[0, 0], [1, 1], [1, 1], [0, 0]])
    img_pad = tf.pad(img, paddings, mode='CONSTANT', constant_values=1.0)
    eroded = -tf.nn.max_pool2d(
        -img_pad, ksize=[1, 3, 3, 1], strides=[1, 1, 1, 1], padding='VALID'
    )
    return eroded


def soft_dilate(img):
    """
    使用最大池化来实现形态学的软膨胀 (Soft Dilation)
    """
    return tf.nn.max_pool2d(
        img, ksize=[1, 3, 3, 1], strides=[1, 1, 1, 1], padding='SAME'
    )


def soft_open(img):
    """形态学软开运算 (先腐蚀，后膨胀)"""
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img, iters=5):
    """
    可导的软骨架提取 (Soft Skeletonization)
    iters: 迭代次数。血管越粗，需要的迭代次数越多。对于视网膜血管，3-5次通常足够。
    """
    skel = tf.zeros_like(img)
    img_iter = img

    for _ in range(iters):
        eroded = soft_erode(img_iter)
        opened = soft_open(eroded)
        skel = skel + tf.nn.relu(eroded - opened)
        img_iter = eroded

    return skel


def soft_dice(y_true, y_pred, smooth=1e-5):
    """标准的 Soft Dice Loss"""
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - tf.reduce_mean(dice)


def soft_cldice(y_true, y_pred, iters=5, smooth=1e-5):
    """Centerline Dice / topology loss (L_Topology)."""
    skel_true = soft_skeletonize(y_true, iters=iters)
    skel_pred = soft_skeletonize(y_pred, iters=iters)

    t_prec_num = tf.reduce_sum(skel_pred * y_true, axis=[1, 2, 3])
    t_prec_den = tf.reduce_sum(skel_pred, axis=[1, 2, 3])
    t_prec = (t_prec_num + smooth) / (t_prec_den + smooth)

    t_sens_num = tf.reduce_sum(skel_true * y_pred, axis=[1, 2, 3])
    t_sens_den = tf.reduce_sum(skel_true, axis=[1, 2, 3])
    t_sens = (t_sens_num + smooth) / (t_sens_den + smooth)

    cl_dice = (2.0 * t_prec * t_sens + smooth) / (t_prec + t_sens + smooth)
    return 1.0 - tf.reduce_mean(cl_dice)


def total_loss(alpha=0.6, beta=0.25, gamma=0.15, iters=5):
    """
    L_total = α L_BCE + β L_Dice + γ L_Topology

    - L_BCE: pixel-wise binary cross-entropy (thin vessels)
    - L_Dice: soft Dice (region overlap)
    - L_Topology: soft centerline Dice / clDice (connectivity)

    Defaults keep BCE dominant so capillaries are not suppressed.
    """
    # Normalize weights for numerical stability if user passes unnormalized values
    s = float(alpha + beta + gamma)
    if s <= 0:
        raise ValueError("alpha + beta + gamma must be > 0")
    alpha, beta, gamma = alpha / s, beta / s, gamma / s

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        smooth = 1e-5
        l_bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
        l_dice = soft_dice(y_true, y_pred, smooth)
        l_topo = soft_cldice(y_true, y_pred, iters=iters, smooth=smooth)
        return alpha * l_bce + beta * l_dice + gamma * l_topo

    loss.__name__ = 'total_loss'
    return loss


def cldice_loss(iters=5, alpha=0.5):
    """
    Soft Dice + clDice.
    alpha: weight of Soft Dice; (1-alpha) is clDice. 0.5 = half/half.
    """

    def loss(y_true, y_pred):
        smooth = 1e-5
        dice_loss_val = soft_dice(y_true, y_pred, smooth)
        cldice_loss_val = soft_cldice(y_true, y_pred, iters=iters, smooth=smooth)
        return alpha * dice_loss_val + (1.0 - alpha) * cldice_loss_val

    return loss


def bce_cldice_loss(iters=5, bce_weight=0.5, dice_alpha=0.5):
    """Backward-compatible wrapper around total_loss. """
    # Map old API: bce_weight * BCE + (1-bce_weight) * (dice_alpha*Dice + (1-dice_alpha)*Topo)
    w_bce = bce_weight
    w_rest = 1.0 - bce_weight
    return total_loss(
        alpha=w_bce,
        beta=w_rest * dice_alpha,
        gamma=w_rest * (1.0 - dice_alpha),
        iters=iters,
    )
