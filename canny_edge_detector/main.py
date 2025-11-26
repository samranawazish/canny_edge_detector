import cv2
import os
import numpy as np
import argparse
from filters import GaussianFilter
from gradient import GradientCompute


def double_threshold(img, low_ratio=0.05, high_ratio=0.15):
    
    high_thresh = img.max() * high_ratio
    low_thresh = high_thresh * low_ratio

    strong = 255
    weak = 70

    result_image = np.zeros_like(img, dtype=np.uint8)

    strong_i, strong_j = np.where(img >= high_thresh)
    weak_i, weak_j = np.where((img <= high_thresh) & (img >= low_thresh))

    result_image[strong_i, strong_j] = strong
    result_image[weak_i, weak_j] = weak

    return result_image, weak, strong


def hysteresis_recursive(img, weak, strong=255):
    #recursive thresholding
    rows, cols = img.shape

    def dfs(r, c):
        if r < 1 or r >= rows - 1 or c < 1 or c >= cols - 1:
            return
        if img[r, c] == strong:
            return
        if img[r, c] == weak:
            img[r, c] = strong
            # recurse into 8 neighbors
            dfs(r + 1, c); dfs(r - 1, c); dfs(r, c + 1); dfs(r, c - 1)
            dfs(r + 1, c + 1); dfs(r - 1, c - 1); dfs(r + 1, c - 1); dfs(r - 1, c + 1)

    strong_points = np.argwhere(img == strong)
    for r, c in strong_points:
        dfs(r, c)

    img[img == weak] = 0
    img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = 0  # border pixels = 0
    return img


def process_image(img_path, output_folder, sigma, T, output_ext):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"no image at: {img_path}")
        return

    base_name = os.path.splitext(os.path.basename(img_path))[0]

    # Step 1: Gaussian filters
    gf = GaussianFilter(sigma, T)
    Gx, Gy, scale = gf.Gx, gf.Gy, gf.scale

    # Step 2: Convolution
    fx = cv2.filter2D(img, cv2.CV_64F, Gx)
    fy = cv2.filter2D(img, cv2.CV_64F, Gy)

    # Step 3: Save fx, fy
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_fx_{sigma}.{output_ext}"),
                cv2.normalize(fx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_fy_{sigma}.{output_ext}"),
                cv2.normalize(fy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))

    # Step 4: Magnitude 
    M = GradientCompute.compute_magnitude(fx, fy, scale_factor=scale)
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_magnitude_{sigma}.{output_ext}"), M)

    # Step 5: Direction + Quantization
    theta = GradientCompute.compute_direction(fx, fy)
    theta_q = GradientCompute.quantize_direction(theta)

    # Save quantized orientations as image with 4 gray levels
    theta_q_img = (theta_q * 85).astype(np.uint8)  # 0,85,170,255
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_quantized_{sigma}.{output_ext}"), theta_q_img)

    # Step 6: Non-Maximum Suppression
    nms = GradientCompute.non_maximum_suppression(M, theta_q)
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_nms_{sigma}.{output_ext}"), nms)

    # Step 7: Double Thresholding
    dt, weak, strong = double_threshold(nms)
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_double_threshold_{sigma}.{output_ext}"), dt)

    # Step 8: Hysteresis
    final = hysteresis_recursive(dt.copy(), weak, strong)
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_final_edges_{sigma}.{output_ext}"), final)

    # Step 9: Special case for sigma = 1 , 2 threshold sets 
    if sigma == 1.0:
        # First threshold pair
        dt1, weak1, strong1 = double_threshold(nms, low_ratio=0.05, high_ratio=0.15)
        final1 = hysteresis_recursive(dt1.copy(), weak1, strong1)
        cv2.imwrite(os.path.join(output_folder, f"{base_name}_final_edges_sigma1_set1.{output_ext}"), final1)

        # Second threshold pair
        dt2, weak2, strong2 = double_threshold(nms, low_ratio=0.1, high_ratio=0.2)
        final2 = hysteresis_recursive(dt2.copy(), weak2, strong2)
        cv2.imwrite(os.path.join(output_folder, f"{base_name}_final_edges_sigma1_set2.{output_ext}"), final2)

    print(f"Result_Images {base_name} (sigma={sigma}) into {output_folder}")


def main():
    parser = argparse.ArgumentParser(description="Batch Gaussian Gradient Edge Detection")
    parser.add_argument("--input_folder", type=str, required=True, help="Path to input folder")
    parser.add_argument("--output_folder", type=str, required=True, help="Path to save results")
    parser.add_argument("--input_ext", type=str, default="png", help="Input file extension (e.g. png, jpg)")
    parser.add_argument("--output_ext", type=str, default="png", help="Output file extension")

    args = parser.parse_args()

    sigma_values = [0.5, 1.0, 2.0]
    T = 0.3

    os.makedirs(args.output_folder, exist_ok=True)

    valid_extensions = [".png", ".jpg"]
    images = [f for f in os.listdir(args.input_folder) if os.path.splitext(f)[1].lower() in valid_extensions]

    if not images:
        print("No images in input folder.")
        return

    for img_file in images:
        img_path = os.path.join(args.input_folder, img_file)
        for sigma in sigma_values:
            process_image(img_path, args.output_folder, sigma, T, args.output_ext)


if __name__ == "__main__":
    main()
