#!/usr/bin/env python3
import os
import shutil
import yaml
import subprocess
import tempfile

import cv2

def blend_images_opencv(image_path1, image_path2, alpha):
    """
    Blend two images using OpenCV.

    Parameters:
        image_path1 (str): Path to the first image.
        image_path2 (str): Path to the second image.
        alpha (float): The blending ratio (0.0 to 1.0).
                       alpha=0.0 results in the first image only,
                       alpha=1.0 results in the second image only.

    Returns:
        np.ndarray: The blended image as an OpenCV image array.

    Raises:
        ValueError: If the images have different dimensions.
    """
    # Read the images
    image1 = cv2.imread(image_path1)
    image2 = cv2.imread(image_path2)
    
    # Check if images have the same dimensions
    if image1.shape != image2.shape:
        raise ValueError("Images must have the same dimensions for blending.")
    
    # Blend the images
    blended_image = cv2.addWeighted(image1, alpha, image2, 1 - alpha, 0)
    
    return blended_image

class DenoisingModel:
    """
    Base class for all denoising models. Inherit this class to implement specific denoising techniques.
    """

    def __init__(self):
        super().__init__()

    def denoise(self, input_dir, output_dir, logger=None):
        """
        Abstract method to perform denoising. Must be implemented in subclasses.

        Parameters:
            input_dir (str): Directory containing input images.
            output_dir (str): Directory to save denoised images.
            logger (Optional): Logger for logging progress and status.

        Raises:
            NotImplementedError: This method must be implemented by subclasses.
        """
        raise NotImplementedError("Denoise method must be implemented by subclasses")


class Deraining(DenoisingModel):
    """
    Implements a denoising model specifically for deraining using an SDE-based model.
    """

    def __init__(self):
        super().__init__()
        self.model_name = "sde-deraining"
        self.base_command = "python3 test.py -no_gt -opt="
        self.conf_file = "path-to-config-file"

    def denoise(self, input_dir, output_dir, groundtruth_path=None, logger=None):
        """
        Perform deraining on images using the SDE model.

        Parameters:
            input_dir (str): Directory containing input images.
            output_dir (str): Directory to save derained images.
            groundtruth_path (Optional[str]): Path to ground truth images, if available.
            logger (Optional): Logger for logging progress and status.
        """
        if logger:
            logger.info("Denoising with SDE Deraining...")
            logger.info("Removing old files from output directory: {}".format(output_dir))
        
        # Update the configuration file with input and output directories
        with open(self.conf_file, 'r') as file:
            config = yaml.safe_load(file)
        config['datasets']['test1']['dataroot_LQ'] = input_dir
        if groundtruth_path is not None:
            config['datasets']['test1']['dataroot_GT'] = groundtruth_path

        # Save updated config to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".yaml", mode='w', dir='/tmp') as temp_file:
            temp_filename = temp_file.name
            yaml.safe_dump(config, temp_file, default_flow_style=False)

        self.command = self.base_command + temp_filename + " -out_path=" + output_dir
        if logger:
            logger.info("Configuration file {} updated.".format(temp_filename))
        
        # Remove files inside the output directory
        for file_name in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file_name)
            if os.path.isfile(file_path):
                os.remove(file_path)

        # Execute the model command
        prev_cwd = os.getcwd()
        os.chdir("path-to-deraining-folder")
        with open(os.devnull, 'w') as devnull:
            subprocess.run(self.command, shell=True, stdout=devnull, stderr=devnull)
        os.chdir(prev_cwd)

        # Cleanup temporary configuration file
        os.remove(temp_filename)
        if logger:
            logger.info("Denoising with SDE Deraining completed.")


class ConvIRDehaze(DenoisingModel):
    """
    Implements a denoising model specifically for dehazing using ConvIR.
    """

    def __init__(self):
        super().__init__()
        self.model_name = "conv-ir-dehaze"
        self.cwd = '../denoising_conv'
        self.checkpoint_path = "path-to-checkpoint"
        self.base_command = f"python main.py --mode test --test_model={self.checkpoint_path} --save_image True --data_dir "

    def denoise(self, input_dir, output_dir, groundtruth_path=None, logger=None):
        """
        Perform dehazing on images using the ConvIR model.

        Parameters:
            input_dir (str): Directory containing input images.
            output_dir (str): Directory to save dehazed images.
            groundtruth_path (Optional[str]): Path to ground truth images, if available.
            logger (Optional): Logger for logging progress and status.
        """
        if logger:
            logger.info("Denoising with ConvIR Dehaze...")
            logger.info("Removing old files from output directory: {}".format(output_dir))

        # Remove files inside the output directory
        for file_name in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file_name)
            if os.path.isfile(file_path):
                os.remove(file_path)

        self.command = self.base_command + input_dir + " --result_dir " + output_dir

        if logger: 
            logger.info("Command: {}".format(self.command))
            logger.info("Number of images in input directory {} : {}".format(input_dir, len(os.listdir(input_dir))))
            logger.info("Output directory: {}".format(output_dir))

        # Execute the model command
        prev_cwd = os.getcwd()
        os.chdir(self.cwd)
        with open(os.devnull, 'w') as devnull:
            subprocess.run(self.command, shell=True, stdout=devnull, stderr=devnull)
        os.chdir(prev_cwd)

        if logger:
            logger.info("Denoising with Conv IR-Dehazing completed.")


class Blender(DenoisingModel):
    """
    Implements a model that blends the results of two denoising models, Deraining and ConvIRDehaze.
    """

    def __init__(self):
        super().__init__()
        self.model_name = "blender"
        self.model1 = Deraining()
        self.model2 = ConvIRDehaze()

    def denoise(self, input_dir, output_dir, groundtruth_path=None, logger=None):
        """
        Perform blending of images denoised by Deraining and ConvIRDehaze models.

        Parameters:
            input_dir (str): Directory containing input images.
            output_dir (str): Directory to save blended images.
            groundtruth_path (Optional[str]): Path to ground truth images, if available.
            logger (Optional): Logger for logging progress and status.
        """
        if logger:
            logger.info("Denoising with Blender...")
            logger.info("Removing old files from output directory: {}".format(output_dir))

        # Remove files inside the output directory
        for file_name in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file_name)
            if os.path.isfile(file_path):
                os.remove(file_path)

        # Temporary directories for each model's output
        temp_dir1 = os.path.join(output_dir, "temp1")
        temp_dir2 = os.path.join(output_dir, "temp2")
        os.makedirs(temp_dir1, exist_ok=True)
        os.makedirs(temp_dir2, exist_ok=True)

        # Denoise with both models
        self.model1.denoise(input_dir, temp_dir1, groundtruth_path, logger)
        self.model2.denoise(input_dir, temp_dir2, groundtruth_path, logger)
        if logger:
            logger.info("Images denoised by the two models: {} and {}".format(os.listdir(temp_dir1), os.listdir(temp_dir2)))

        # Blend results from both models
        for filename in os.listdir(temp_dir1):
            image_path1 = os.path.join(temp_dir1, filename)
            image_path2 = os.path.join(temp_dir2, filename)
            blended_image = blend_images_opencv(image_path1, image_path2, 0.35)
            cv2.imwrite(os.path.join(output_dir, filename), blended_image)

        # Cleanup temporary directories
        shutil.rmtree(temp_dir1)
        shutil.rmtree(temp_dir2)

        if logger:
            logger.info("Denoising with Blender completed.")
            logger.info("Denoised images: {}".format(os.listdir(output_dir)))


# Dictionary of available denoising models
denoise_dict = {
    "sde-deraining": Deraining(),
    "conv-ir-dehaze": ConvIRDehaze(),
    "blender": Blender()
}

def get_denoising_model(model_name):
    """
    Retrieve an instance of the specified denoising model.

    Parameters:
        model_name (str): The name of the denoising model to retrieve.

    Returns:
        DenoisingModel: An instance of the requested denoising model.
    """
    return denoise_dict[model_name]
