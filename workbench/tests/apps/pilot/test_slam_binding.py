"""Verify the live Pilot broker choice without starting a DDS participant."""
from types import SimpleNamespace

from elesim_pilot.main import _ControlFacade
from elesim_protocol import (CAPABILITY_LIDAR, CAPABILITY_STREAM_RGBD, MEDIA_KIND_RGBD,
                             MEDIA_SECURITY_NONE, MEDIA_TRANSPORT_DDS,
                             EndpointDescriptor, MediaStreamDescriptor)


def test_inspection_uses_full_broker_and_stops_optional_decode_at_budget():
    bound = []
    facade = SimpleNamespace(_rgbd_left_preview_topic='/preview', _dds_settings=object(),
                             _slam=SimpleNamespace(wrist=SimpleNamespace(digest='wrist'),
                                                   bind=bound.append))
    left = MediaStreamDescriptor(MEDIA_TRANSPORT_DDS, MEDIA_KIND_RGBD, '/source',
                                 MEDIA_SECURITY_NONE, 'encoded-rgbd-v1')
    descriptor = EndpointDescriptor('unit', 'sim', (CAPABILITY_STREAM_RGBD, CAPABILITY_LIDAR),
                                    {'rgbd': left}, 'boot').to_dict()
    _ControlFacade._bind_mapping_source(facade, descriptor, '/full', '')
    route, = bound
    assert route.choices == ('auto', 'lidar', 'rgbd', 'lidar_inspection')
    photo = route.open_source('lidar')
    assert photo._camera._topics == {'left': '/preview'}
    assert photo._camera.diagnostics['mode'] == 'color'
    survey = route.open_source('lidar_inspection')
    assert survey._camera._topics == {'left': '/full'}
    assert survey._camera.diagnostics['mode'] == 'rgbd'
    survey.stop_inspection()
    assert survey._camera.diagnostics['mode'] == 'color'
    photo.close()
    survey.close()
    _ControlFacade._bind_mapping_source(facade, descriptor, '', '')
    assert 'lidar_inspection' not in bound[-1].choices
