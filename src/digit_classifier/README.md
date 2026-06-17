# Digit Classifier

## Model Architecture

```mermaid
flowchart TB
    A["Input<br/>B x 1 x 28 x 28"]
    F["Flatten<br/>B x 1568"]

    subgraph CNN["self.cnn - Feature Extractor"]
        direction LR
        B["Conv2d + ReLU<br/>B x 16 x 28 x 28"]
        C["MaxPool2d<br/>B x 16 x 14 x 14"]
        D["Conv2d + ReLU<br/>B x 32 x 14 x 14"]
        E["MaxPool2d<br/>B x 32 x 7 x 7"]
        B --> C --> D --> E
    end

    subgraph CLASSIFIER["self.classifier - Classifier"]
        direction LR
        G["Linear + ReLU<br/>B x 128"]
        H["Linear<br/>B x 10 logits"]
        G --> H
    end

    A --> CNN
    CNN --> F
    F --> CLASSIFIER
```

`B` represents the batch size. It is not hardcoded in the model, so the
network can process batches of different sizes.

The convolutional layers extract spatial features from the input images.
Pooling reduces the spatial dimensions, and the classifier maps the
flattened features to ten class logits, one for each MNIST digit.
