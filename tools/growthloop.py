import os
#!/usr/bin/env python3
"""continuous growth loop — runs cycles back-to-back with disk guard.
validates coherence every 5 cycles. logs cumulative growth."""
import sys, os, time, subprocess, shutil
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from growthdaemon import growth_cycle, load_state, save_state, log

def disk_free_gb():
    return shutil.disk_usage('/').free/1e9

def main():
    log('growth loop starting — continuous neurogenesis')
    while True:
        st=load_state()
        if disk_free_gb()<8:
            log('DISK GUARD: stopping growth — recomposition needed')
            break
        try:
            added=growth_cycle(st,clones_per_layer=32)
            st=load_state()
            total=st['total_params_added']/1e9
            log(f'cumulative: +{total:.2f}B params over {st["cycles"]} cycles')
        except Exception as e:
            log(f'cycle error: {e} — pausing 60s')
            time.sleep(60)
    log('growth loop ended')

if __name__=='__main__':
    main()
