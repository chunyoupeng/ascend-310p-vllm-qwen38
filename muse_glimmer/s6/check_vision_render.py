"""CPU-only transport check; never requests generation. Run on the isolated loopback host."""
import json
from pathlib import Path

from muse_glimmer.bench_vision import Image, calibrate
from muse_glimmer.client import request
from muse_glimmer.s6.wave_vision import IMAGE, bind_image, single_image


def render(body):
    fields = {k: body[k] for k in ('model', 'messages', 'chat_template_kwargs') if k in body}
    with request(18004, '/tokenize', fields) as (response, _):
        data = json.load(response)
    ids = data['tokens']
    start = ids.index(IMAGE) - 1
    end = start + ids.count(IMAGE) + 2
    print(json.dumps(dict(total=len(ids), start=start, end=end, first=ids[start], last=ids[end - 1])), flush=True)
    return ids, ids[start:end]


if __name__ == '__main__':
    fixtures = Path('muse_glimmer/fixtures')
    screen = Image((fixtures / 'screen.png').read_bytes(), '735842')
    chart = Image((fixtures / 'chart.png').read_bytes(), 'South')
    body, _, _ = calibrate(18004, 'Muse-Glimmer-1.5-30B', 'low', 20000, 2048, 'single', screen, chart, False)
    image = single_image(body)
    with request(18004, '/tokenize', {k: body[k] for k in ('model', 'messages', 'chat_template_kwargs')}) as (r, _):
        ids = json.load(r)['tokens']
    if not bind_image(image, ids, (6656, 6656, 6688), {'muse_wave': 'a' * 32}):
        raise ValueError('expected image in B')
    print(json.dumps(dict(expected_uuid=image['uuid'])), flush=True)
    full, slot = render(body)
    _, helper_slot = render(dict(model=body['model'], max_tokens=1, messages=[dict(role='user', content=[image])]))
    if full != ids or slot != helper_slot:
        raise ValueError('incorrect slot or template tokenization')
