#!/usr/bin/env python3
"""Count conversions and W8A8 matrix edges in one rank's msprof op_summary.

Neighbors are observed stream order, not tensor IDs. In particular AR is
invisible in this export and multiple outputs of a kernel can be interleaved.
Projection names use both matrix dimensions, not just the activation size.
"""
import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal

if __package__:
    from .v8_prefill_trace import projection
else:
    from v8_prefill_trace import projection


QBM = 'QuantBatchMatmulV3'
TD = 'TransData'


def report(records):
    streams = defaultdict(list)
    for row in records:
        streams[row['Device_id'], row['Stream ID']].append(row)
    if len({device for device, stream in streams}) != 1:
        raise ValueError('expected one device')
    edges, conversions, buckets = (defaultdict(list) for _ in range(3))
    for stream in streams.values():
        stream.sort(key=lambda t: Decimal(t['Task Start Time(us)']))
        for i, op in enumerate(stream):
            kind = op['OP Type']
            if kind not in (TD, QBM):
                continue
            before = stream[i-1] if i else {}
            after = stream[i+1] if i+1 < len(stream) else {}
            prev_op, next_op = (x.get('OP Type', '') for x in (before, after))
            api = op['Op Name'].split('_')[0]
            duration = Decimal(op['Task Duration(us)'])
            if kind == QBM:
                name, rows = projection(op['Input Shapes'])
                adjacent = [x.get('OP Type') == TD and x['Op Name'].startswith(api + '_')
                            and x['Input Formats'] == src and x['Output Formats'] == dst
                            for x, src, dst in ((before, 'ND', 'FRACTAL_NZ'),
                                                (after, 'FRACTAL_NZ', 'ND'))]
                edges[api, name, rows, op['Input Formats'], op['Output Formats'], *adjacent].append(duration)
                continue
            inputs = op['Input Formats']
            outputs = op['Output Formats']
            matrix = after if inputs == 'ND' else before
            label = api
            if matrix.get('OP Type') == QBM and matrix['Op Name'].startswith(api + '_'):
                label = projection(matrix['Input Shapes'])[0]
            elif api == 'aclnnMatmulWeightNz':
                if (inputs == 'ND' and matrix.get('Output Shapes', '').strip('"').startswith('2,')) or (
                        outputs == 'ND' and op['Output Shapes'].strip('"').endswith(',24')):
                    label = 'BA'
            fields = tuple(op[f'{end} {field}'].strip('"') for end in ('Input', 'Output')
                           for field in ('Shapes', 'Formats', 'Data Types'))
            conversions[api, label, prev_op, next_op, *fields].append(duration)
            buckets[label, inputs, outputs, op['Input Data Types']].append(duration)

    def summarize(groups, columns):
        return [dict(zip(columns.split(), key), count=len(d), ms=float(sum(d) / 1000))
                for key, d in sorted(groups.items(), key=lambda v: -sum(v[1]))]

    return dict(count=sum(map(len, conversions.values())),
                ms=float(sum(map(sum, conversions.values())) / 1000),
                by_projection=summarize(buckets, 'projection from to dtype'),
                qbm=summarize(edges, 'api projection rows inputs output input_td output_td'),
                transdata=summarize(conversions, 'api projection prev next x_shape x_format x_type '
                                                 'y_shape y_format y_type'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    args = parser.parse_args()
    with open(args.csv, encoding='utf-8-sig', newline='') as csvfile:
        print(json.dumps(report(csv.DictReader(csvfile)), indent=2))
