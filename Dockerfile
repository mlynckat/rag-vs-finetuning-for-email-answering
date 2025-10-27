FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

RUN apt update
RUN apt install -y git git-lfs nano python3 python3-pip
RUN python3 -m pip install --no-cache-dir --upgrade pip

# install torch with the correct cuda version, check nvcc --version
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# install Hugging Face Libraries
RUN pip3 install "transformers==4.26.0" "datasets==2.9.0" "accelerate==0.16.0" "evaluate==0.4.0" --upgrade
# install deepspeed and ninja for jit compilations of kernels
RUN pip3 install "deepspeed==0.9.3" ninja --upgrade
# install additional dependencies needed for training
RUN pip3 install rouge-score nltk py7zr tensorboard


WORKDIR /usr/src/app
COPY . .
RUN pip install -r requirements.txt

#RUN python3 -m spacy download en_core_web_sm

RUN python3 -m pip install -U "itsdangerous<2.1.0"

EXPOSE 22