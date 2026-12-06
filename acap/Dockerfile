ARG ARCH=aarch64
ARG VERSION=12.11.0
ARG UBUNTU_VERSION=24.04
ARG REPO=axisecp
ARG SDK=acap-native-sdk

FROM ${REPO}/${SDK}:${VERSION}-${ARCH}-ubuntu${UBUNTU_VERSION}

ARG CHIP=artpec9

WORKDIR /opt/app
COPY ./app .
COPY ./model ./model

RUN test -f /opt/app/model/pool_snow_ice_artpec9.tflite || \
    (echo "ERROR: Missing acap/model/pool_snow_ice_artpec9.tflite. Train/quantize or download from CI first." && exit 1)

RUN test -f /opt/app/model/model_meta.txt || \
    printf "scale=0.00390625\nzero_point=0\nis_int8=0\ninput_width=224\ninput_height=224\nnum_classes=3\n" > /opt/app/model/model_meta.txt

RUN cp "/opt/app/manifest.json.${CHIP}" /opt/app/manifest.json && \
    . /opt/axis/acapsdk/environment-setup* && \
    acap-build . \
        -a 'model/pool_snow_ice_artpec9.tflite' \
        -a 'model/model_meta.txt' \
        -a 'labels.txt'
