"""V4.1 callable entry. Native dynamics, observation estimates and readout stay separate."""
import argparse
import json
from pathlib import Path

from benchmark_v4.readout.vector80.interface import contact_array, causal_window
from benchmark_v4.readout.vector80.v41_export import Episode, export_discrete, export_observation
from benchmark_v4.observations.friction_patch import infer_patch
from benchmark_v4.readout.vector80.continuum_v41 import export_continuum
from benchmark_v4.readout.vector80.grasp_v41 import export_grasp, export_native_grasp

__all__=['contact_array','causal_window','Episode','export_discrete','export_continuum','export_grasp','export_native_grasp','export_observation','infer_patch']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('anchors',help='Print the bounded discrete validation menu; no simulation')
    export=sub.add_parser('export-discrete',help='Export an immutable native discrete episode')
    export.add_argument('raw',type=Path)
    export.add_argument('output',type=Path)
    continuum=sub.add_parser('export-continuum',help='Area-integrate complete Isaac FEM/Hydro raw')
    continuum.add_argument('raw',type=Path)
    continuum.add_argument('output',type=Path)
    for name,help_text in [('export-observation','Export a single-pad SDF or elastic replay'),
                           ('export-native-grasp','Export native point-contact arrays for both pads')]:
        command=sub.add_parser(name,help=help_text)
        command.add_argument('raw',type=Path)
        command.add_argument('output',type=Path)
    grasp=sub.add_parser('export-grasp',help='Export both estimated pads with explicit unsupported frames')
    grasp.add_argument('capture',type=Path)
    grasp.add_argument('response',type=Path)
    grasp.add_argument('output',type=Path)
    check=sub.add_parser('check-window',help='Read and validate the first causal window')
    check.add_argument('episode',type=Path)
    args=p.parse_args()
    if args.command=='anchors':
        from benchmark_v4.tools.friction_v41 import anchors
        print(json.dumps(anchors(),indent=2))
    elif args.command in ('export-discrete','export-continuum','export-observation','export-native-grasp'):
        from benchmark_v4.paths import owned_output
        fn={'export-discrete':export_discrete,'export-continuum':export_continuum,
            'export-observation':export_observation,
            'export-native-grasp':export_native_grasp}[args.command]
        print(json.dumps(fn(args.raw,owned_output(args.output)),indent=2))
    elif args.command=='export-grasp':
        from benchmark_v4.paths import owned_output
        print(json.dumps(export_grasp(args.capture,args.response,owned_output(args.output)),indent=2))
    else:
        data=Episode(args.episode)
        if not len(data):
            raise ValueError('No complete causal window')
        w=data[0]
        print(json.dumps(dict(windows=len(data),shape=list(w['force_uvn_N'].shape),
                              time_s=w['time_s'].tolist(),valid_components=int(w['valid'].sum()))))


if __name__=='__main__':
    main()
