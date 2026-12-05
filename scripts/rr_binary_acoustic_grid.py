"""Architectures and frontends for the acoustic representation experiments."""

ACOUSTIC_GRID = {
    'mobilenet_large_mfcc': ('mobilenet_large', 'mfcc'),
    'mobilenet_large_logmel': ('mobilenet_large', 'mfcc_logmel'),
    'cnn_mfcc': ('cnn', 'mfcc'),
    'cnn_logmel': ('cnn', 'mfcc_logmel'),
    'swishnet': ('swishnet', 'mfcc'),
    'swishnet_logmel': ('swishnet', 'mfcc_logmel'),
    'mobilenet_large_recording_logmel': ('mobilenet_large', 'recording_logmel'),
    'cnn_recording_logmel': ('cnn', 'recording_logmel'),
    'swishnet_recording_logmel': ('swishnet', 'recording_logmel'),
}


def recording_input(frontend):
    return frontend.startswith('recording_')
