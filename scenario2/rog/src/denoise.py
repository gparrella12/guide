#!/usr/bin/env python3
import os
import shutil
import yaml
import subprocess
import tempfile

class DenoisingModel():
    def __init__(self, ):
        super().__init__()
        
    def denoise(self, input_dir , output_dir ,logger=None):
        raise NotImplementedError("Denoise method must be implemented by subclasses")

class DenoiserRog(DenoisingModel):
    def __init__(self):
        super().__init__()
        self.model_name = "denoiser-rog"
        self.base_command = "python test_rog.py -opt="
        
    def denoise(self, input_dir, output_dir , groundtruth_path = None ,logger=None, conf_file = None):
        
        if logger:
            logger.info("Denoising with {}".format(self.model_name))
            logger.info("Removing old files from output directory: {}".format(output_dir))
        
        if conf_file is not None:
            self.conf_file = conf_file
        # read the configuration file and update the input and output directories        
        with open(self.conf_file, 'r') as file:
            config = yaml.safe_load(file)        
        config['datasets']['test1']['dataroot_LQ'] = input_dir
        if groundtruth_path is not None:
            config['datasets']['test1']['dataroot_GT'] = groundtruth_path
        # save the file in the same folder with a temoporary name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".yaml", mode='w') as temp_file:
            temp_filename = temp_file.name
            yaml.safe_dump(config, temp_file, default_flow_style=False)
        self.command = self.base_command + temp_filename + " -out_path=" + output_dir 

            
        if logger:
            logger.info("Configuration file {} updated.".format(temp_filename))
        
        os.makedirs(output_dir, exist_ok=True)
        # remove only the files inside the output directory
        for file_name in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file_name)
            if os.path.isfile(file_path):
                os.remove(file_path)
        # run the command
        prev_cwd = os.getcwd()
        os.chdir("")  # MODIFY
        
        with open(os.devnull, 'w') as devnull:
            subprocess.run(self.command, shell=True, stdout=devnull, stderr=devnull)
        
        os.chdir(prev_cwd)
        os.remove(temp_filename)
        if logger:
            logger.info("\n\nDenoising completed.")
    

            
denoise_dict = {
    "denoiser-rog": DenoiserRog()
}

def get_denoising_model(model_name):
    return denoise_dict[model_name]
