import torch
import segmentation_models_pytorch as smp

def create_segmentation_model():
    """
    Creates a UNet++ model with a ConvNeXt backbone.

    Returns:
        torch.nn.Module: The created model.
    """
    model = smp.Unet(
        encoder_name="tu-convnext_tiny",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1, # Output is a single-channel mask
    )
    return model

def main():
    print("Creating the Corneal Nerve Segmentation Model...")
    model = create_segmentation_model()
    print("Model created successfully!")
    print("\nModel Architecture:")
    print(model)

    # You can also test with a dummy input
    try:
        dummy_input = torch.randn(1, 3, 256, 256)
        output = model(dummy_input)
        print("\nSuccessfully tested with a dummy input of shape (1, 3, 256, 256).")
        print(f"Output shape: {output.shape}")
    except Exception as e:
        print(f"\nAn error occurred during a test with a dummy input: {e}")

if __name__ == "__main__":
    main()
