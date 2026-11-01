# multimodal-legacy plus what LTX-2.5 needs: LTX2Pipeline exists only on
# diffusers main (pinned to a commit), and encode_video muxes audio with PyAV
# (18.x: 19 needs Python 3.12, the base image is 3.11).
# Built FROM the multimodal-legacy image; on AIC the BuildConfig substitutes
# that ImageStream for this FROM.
FROM multimodal-legacy

# transformers 5.10: first release with Gemma4Unified, LTX-2.5's text encoder.
# huggingface-hub 1.x: diffusers main would pull 2.x, which transformers 5.x rejects.
RUN pip install --no-cache-dir \
      "diffusers @ git+https://github.com/huggingface/diffusers@86ef420b17363c28e36ebad6b58555e9aa8feda2" \
      av==18.1.0 \
      transformers==5.10.0 \
      huggingface-hub==1.33.0

COPY servers/ /app/servers/
