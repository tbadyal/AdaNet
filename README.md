# AdaNet

AdaNet is an experimental GPU neural-network implementation written in Ada. It provides a small neural-network framework backed by CUDA, cuDNN, cuBLAS, cuRAND, NVRTC, and NVIDIA Management Library bindings, plus utilities for tensors, images, datasets, and training.

The main training path builds a ResNet-50-style network for CIFAR-10 and uses Adam optimization, cross-entropy loss, softmax output, checkpoint saving, and training/validation reporting.

## Features

- Sequential GPU model composition
- Residual identity and convolutional blocks
- Convolution, batch normalization, activation, pooling, flatten, fully connected, softmax, dropout, and cross-entropy layers
- CUDA/cuDNN forward, backward, and parameter-update operations
- Adam weight and bias optimizer
- 4D NCHW tensors with host/device transfers
- Tensor arithmetic, random initialization, printing, plotting, resizing, and image loading
- CIFAR-10 binary-data conversion, shuffling, mini-batch creation, normalization, and mean/standard-deviation calculation
- Network save/load support through `cache.bin`
- NVIDIA GPU temperature monitoring

## Requirements

AdaNet is developed for Linux with NVIDIA CUDA hardware. A successful build requires:

- A GNAT Ada compiler
- GPRBuild
- A working NVIDIA CUDA toolkit and driver
- NVIDIA cuDNN
- CUDA libraries: `cuda`, `cudart`, `curand`, `nvrtc`, `nvidia-ml`, `cublas`, and `cudnn`
- The external Ada projects referenced by `adanet.gpr`:
  - `alog`
  - `AUnit`
  - `GNATColl`
  - `Florist`
  - `PLplot`
  - `OpenCVAda`

The project also uses generated Ada bindings in `bindings/` and the GPR project in `adanet.gpr`.

## Building

Build all executable mains declared in `adanet.gpr`:

```bash
gprbuild -P adanet.gpr
```

GPRBuild normally places the executables and object files under `obj/`.

You can build a named target directly, for example:

```bash
gprbuild -P adanet.gpr test_main.adb
gprbuild -P adanet.gpr make_cifar10.adb
```

Build paths for the external GPR files must be available through `GPR_PROJECT_PATH` or your local Ada environment.

## CIFAR-10 Dataset

The repository includes the CIFAR-10 label metadata and redirect page, but not the binary dataset or generated training files.

1. Download the CIFAR-10 binary dataset.
2. Put these files in `cifar10/data/`:

```text
data_batch_1.bin
data_batch_2.bin
data_batch_3.bin
data_batch_4.bin
data_batch_5.bin
test_batch.bin
```

3. Create the prepared-data directory:

```bash
mkdir -p cifar10/prep
```

4. Run `make_cifar10` from the `obj/` directory so the executable's `../cifar10/...` paths resolve to the repository:

```bash
cd obj
./make_cifar10
```

This converts the original 32 x 32 RGB images to 64 x 64 images and writes:

```text
cifar10/prep/cifar10_train_images.bin
cifar10/prep/cifar10_test_images.bin
```

The conversion and training programs currently use paths relative to `obj/`; run those executables from `obj/`.

## Training

The complete training example is in `src/test_main.adb`. It creates the network, loads CIFAR-10, normalizes inputs using the training-set mean and standard deviation, trains for 100 epochs, and validates after each epoch.

Run it from `obj/`:

```bash
cd obj
./test_main
```

The training loop:

- Shuffles and splits CIFAR-10 into mini-batches
- Runs forward and backward passes through the GPU network
- Updates parameters with Adam
- Reports loss and accuracy
- Pauses while GPU temperature reaches at least 85 degrees Celsius

The primary model begins with 7 x 7 convolution, batch normalization, ReLU, and max pooling. It then adds residual blocks with channel scales of 64/256, 128/512, 256/1024, and 512/2048, followed by average pooling, flattening, a 10-class fully connected layer, softmax, and cross-entropy loss.

## Command-Line Training and Inference

`src/main.adb` provides a smaller command-line entry point with mutually exclusive `-run` and `-train` sections.

Train for a number of epochs:

```bash
cd obj
./main -train -n 100 -b 64
```

Resume the last saved checkpoint:

```bash
./main -train -n 100 -b 64 -r
```

Run inference on an image:

```bash
./main -run -i /absolute/path/to/image.png
```

The CLI options are:

| Option | Section | Description |
| --- | --- | --- |
| `-train` | Training | Select training mode |
| `-n <epochs>` | Training | Set the number of epochs |
| `-b <batch_size>` | Training | Set the batch size |
| `-r` | Training | Load `cache.bin` and resume |
| `-run` | Inference | Select inference mode |
| `-i <image>` | Inference | Select an existing image file |

In training mode, AdaNet creates or opens `cache.bin`, saves the best-accuracy checkpoint, and plots loss and accuracy. In inference mode, it loads the checkpoint and prints the predicted CIFAR-10 class and softmax output.

Note: `main.adb` is not currently included in the `for Main use` list in `adanet.gpr`; build it explicitly or add it to that list.

## Examples and Tests

The GPR project declares these executable mains:

| Executable | Purpose |
| --- | --- |
| `test_flatten` | Exercises flatten forward and backward tensor shapes |
| `cifar10_test` | Loads/prepares CIFAR-10 data and displays normalized or augmented batches |
| `make_cifar10` | Converts original CIFAR-10 binary batches to AdaNet image files |
| `test_conv` | Loads images and tests a 64-filter convolution |
| `test_pool` | Tests max pooling and tensor display |
| `test_main` | Runs the full CIFAR-10 residual-network training example |
| `testml` | Queries NVIDIA NVML and prints GPU temperature |

Run individual tests with:

```bash
gprbuild -P adanet.gpr test_flatten.adb
cd obj
./test_flatten
```

Several tests use hard-coded or repository-relative image paths and are intended as development diagnostics rather than a portable automated test suite.

## Library Overview

### Core packages

- `tensors` - NCHW tensor allocation, host/device storage, arithmetic, random values, image I/O, output, and plotting
- `storage` - Base host-memory storage and indexed tensor data
- `storage.image` - Paired image and one-hot label storage
- `storage.stream` / `storage.io` - Binary streams and image serialization
- `data.cifar10` - CIFAR-10 loading, shuffling, mini-batches, mean, and standard deviation
- `solvers` - Adam optimizer state and updates
- `argparse` - `-train` and `-run` command-line parsing

### CUDA packages

- `cuda` - CUDA, cuDNN, cuBLAS, cuRAND, NVRTC, and NVML status checks
- `cuda.cudnn` - Sequential model and cuDNN layer implementations
- `cuda.cudnn.make` - Constructors for convolution, pooling, activations, batch normalization, dropout, residual blocks, and output layers
- `cuda.driver` - NVRTC kernel compilation and CUDA driver execution
- `cuda.curand` - CUDA random source access
- `cuda.util` - Device selection and GPU temperature queries
- `cuda.io` - CUDA host/device memory and memory-copy operations

## Component Architecture

AdaNet separates data storage, tensor operations, neural-network layers, CUDA execution, and command-line programs into small Ada packages.

```text
Executable
  |  training, inference, preprocessing, or unit-style test
  v
sequential_t
  |  ordered list of layer_t'class objects
  v
cuDNN/CUDA layers
  |  forward, backward, and parameter-update operations
  v
tensor_t
  |  host data plus device memory and cuDNN descriptors
  v
storage_t + CUDA/cuRAND/Adam/NVML/CUDA driver services
```

### Component Summary

| Component | Main source | Responsibility |
| --- | --- | --- |
| GPR project | `adanet.gpr` | Defines source directories, object output, compiler/binder/linker settings, library links, and executable mains |
| Tensor storage | `src/storage.ads`, `src/storage.adb` | Owns host-side NCHW float arrays and provides indexing, allocation, arithmetic, serialization, and display operations |
| Tensor API | `src/tensors.ads`, `src/tensors.adb` | Adds CUDA-device memory, cuDNN tensor/filter descriptors, random initialization, host/device transfer, and tensor operations |
| CUDA memory | `src/cuda-io.ads`, `src/cuda-io.adb` | Allocates device memory and performs host-to-device, device-to-host, memset, and copy operations |
| CUDA status | `src/cuda.ads`, `src/cuda.adb` | Provides centralized error checks for CUDA, cuDNN, cuBLAS, cuRAND, NVRTC, NVML, and CUDART calls |
| Random tensors | `src/cuda-curand.ads/.adb`, `src/tensors-random.ads/.adb` | Initializes tensors through GPU cuRAND or CPU Ada random kernels |
| CUDA kernels | `src/cuda-driver.ads/.adb`, `src/cuda-driver-kernels.ads/.adb` | Compiles NVRTC sources to PTX and executes named kernels with CUDA driver arguments |
| Adam solver | `src/solvers.ads/.adb` | Maintains first and second moments and updates parameter and gradient tensors |
| Dataset interface | `src/data.ads` | Defines the common dataset operations for initialization, mini-batches, shuffling, memory release, mean, and standard deviation |
| CIFAR-10 dataset | `src/data-cifar10.ads/.adb` | Loads serialized CIFAR-10 images, shuffles records, creates mini-batches, and calculates RGB statistics |
| Image storage | `src/storage-image.ads/.adb` | Stores an image tensor and one-hot label tensor as one data record |
| Binary I/O | `src/storage-stream.ads/.adb`, `src/storage-io.ads/.adb` | Creates streams and serializes prepared image/label data |
| cuDNN layers | `src/cuda-cudnn.ads`, `src/cuda-cudnn.adb` | Implements the layer lifecycle and concrete convolutional, normalization, activation, pooling, and loss layers |
| Layer constructors | `src/cuda-cudnn-make.ads/.adb` | Provides factory functions for assembling networks and residual blocks |
| GPU utilities | `src/cuda-util.ads/.adb` | Initializes NVML, selects a CUDA device, shuts down NVML, and reads GPU temperature |
| CLI parsing | `src/argparse.ads/.adb` | Parses mutually exclusive training and inference modes and their options |
| Ada bindings | `bindings/*.ads` | Generated declarations used to call CUDA, cuDNN, cuBLAS, cuRAND, NVRTC, NVML, and system APIs |

### Storage and Tensor Data

`storage_t` owns a host-side 1D Ada float array plus `n`, `c`, `h`, and `w` dimensions. This array is logically NCHW:

- `n`: batch size
- `c`: channels
- `h`: height
- `w`: width

`tensor_t` extends `storage_t` with:

- `d_address`: device-memory address
- `desc`: cuDNN tensor descriptor
- `fdesc`: cuDNN filter descriptor

Tensor creation allocates both host and GPU storage, initializes the device buffer, and creates NCHW tensor and filter descriptors. `to_device` and `to_host` control synchronization between the host and CUDA device. Random tensor constructors may use GPU cuRAND or CPU Ada random implementations.

The tensor API also includes element arithmetic, scalar arithmetic, one-hot encoding/decoding, tensor copying, reshape operations, image loading, printing, display windows, resizing, serialization, and loss/accuracy plotting.

### Dataset Components

The CIFAR-10 package loads AdaNet-serialized `image_t` records. It then:

1. Adds records to an indefinite-vector dataset.
2. Optionally randomizes records with the shuffled Ada random generator.
3. Groups records into mini-batches of the requested batch size.
4. Computes per-channel mean and standard deviation for normalization.
5. Copies image and label host data into network tensors before each forward pass.

The conversion executable reads the official 3073-byte CIFAR-10 records, extracts the label and RGB byte data, normalizes pixels to `[0,1]`, creates one-hot labels, resizes 32 x 32 images to 64 x 64, and writes AdaNet binary image records.

### Sequential Model

`sequential_t` owns an ordered vector of polymorphic `layer_t'class` objects. Initialization uses one input tensor for the first layer, propagates each layer's `y` tensor to the next layer, and propagates backward-gradient tensors in reverse.

Each layer participates in the same lifecycle:

- `init(x)`: allocate descriptors and outputs for a given input
- `ibwd(dy)`: configure the backward-pass input gradient
- `fwd`: execute the forward operation
- `bwd`: execute the backward operation
- `upd`: update learnable parameters, if applicable
- `save` / `load`: serialize learnable state, if applicable
- `free`: release host/device and descriptor resources

The sequential model provides `fwd`, `bwd`, and `upd` loops across all layers, while `loss` and `accuracy` read the final cross-entropy layer.

### Layer Types

| Layer | Description |
| --- | --- |
| Convolution | NCHW cross-correlation/convolution with configurable kernel, stride, dilation, and padding; owns filters, biases, gradients, cuDNN algorithms, workspace, and Adam solvers |
| Batch normalization | Supports cuDNN per-activation or spatial modes; tracks learned scale/bias, rolling statistics, and Adam state |
| Activation | Applies cuDNN sigmoid, ReLU, tanh, clipped-ReLU, or ELU activation |
| Pooling | Applies cuDNN max or average pooling with configurable kernel, stride, and padding |
| Dropout | Uses a cuDNN dropout descriptor, random state, and reserve memory |
| Flatten | Reshapes the input activation volume for the fully connected layer |
| Fully connected | Implements a matrix product with CUDA/cuBLAS and owns learned weights, biases, gradients, and Adam solvers |
| Softmax | Uses cuDNN instance or channel softmax and exposes predicted probabilities |
| Cross entropy | Computes training loss and classification accuracy from softmax-like output and one-hot labels |

### Residual Blocks

`identity_block` combines three convolutions: 1 x 1, 3 x 3, and 1 x 1. It batch-normalizes and activates the first two paths and adds the original residual input to the final 1 x 1 convolution output before a final ReLU.

`convolutional_block` uses the same 1 x 1, 3 x 3, 1 x 1 structure but adds a learned 1 x 1 projection on the residual shortcut. The projection convolution and its batch-normalization layer use the block stride, so the shortcut can match a spatially reduced or channel-expanded main path.

### Training and Checkpoint Components

The Adam solver tracks:

- Parameter tensor `f`
- Gradient tensor `df`
- First moment `Vdf`
- Second moment `Sdf`
- Learning rate `alpha`
- Momentum factors `beta1` and `beta2`
- Numerical stability value `epsilon`
- Weight decay `wd`

The sequential checkpoint format begins with accuracy and loss values, followed by each saveable layer's state. Pooling, activation, dropout, flatten, softmax, and cross-entropy layers have no learnable state, so they do not write additional checkpoint data. Loading resets the stream and restores learned values from the checkpoint in layer order.

The main training path keeps the best validation accuracy and writes `cache.bin` when accuracy improves. Inference opens the same file, loads the network, transfers an input image to the first tensor, runs a forward pass, and decodes the last softmax probabilities.

### Model API

The factory package provides a declarative way to assemble a network:

```ada
net.add(cuda.cudnn.make.convolution(
  cuda.cudnn.CROSS_CORRELATION, 64, 7, 7, stride => 2));
net.add(cuda.cudnn.make.batchnorm(cuda.cudnn.PER_ACTIVATION));
net.add(cuda.cudnn.make.activation(cuda.cudnn.RELU));
net.add(cuda.cudnn.make.flatten);
net.add(cuda.cudnn.make.fullyconnected(10));
net.add(cuda.cudnn.make.softmax(cuda.cudnn.INSTANCE));
net.add(cuda.cudnn.make.crossentropyloss);
net.init(x, dy);
```

The network supports:

```ada
net.fwd;  -- Forward pass
net.bwd;  -- Backward pass
net.upd;  -- Parameter update
net.save(file);
net.load(file);
```

## Current Source Notes

- `src/main.adb` calls `cuda.cudnn.make.input` and `net.init(args.batch_size)`, while the current declarations provide neither an input factory nor a one-argument network initializer. The matching implementation API uses tensor inputs and `net.init(x, dy)`, as shown in `src/test_main.adb`.
- `obj/` is generated and ignored by Git.
- `cache.bin` and prepared CIFAR-10 files are generated runtime artifacts and should not be committed.
- Some test source files contain hard-coded absolute image paths outside the repository. Adjust those paths before running the affected tests.

## Repository Layout

```text
adanet.gpr       GPRBuild project and executable definitions
bindings/        Generated Ada bindings for CUDA, cuDNN, and system libraries
src/             AdaNet implementation and executable programs
cifar10/data/    CIFAR-10 metadata and downloaded binary batches
cifar10/prep/    Generated AdaNet CIFAR-10 image files
img/             Development images and sample outputs
LICENSE.md       GNU GPLv3 license
```

## License

AdaNet is distributed under the [GNU General Public License v3.0](LICENSE.md).
