#!/bin/bash
# pipe_ab.sh OUT ROUNDS ARM...: paired rounds, the arms' order rotated (reversed every other cycle)
cd /home/user/work; out=$PWD/$1; R=$2; shift 2; A=("$@"); n=$#
for r in $(seq 0 $((R-1))); do o=(); for i in $(seq 0 $((n-1))); do o+=(${A[$(((i+r)%n))]}); done
 [ $(((r/n)%2)) = 1 ] && o=($(printf '%s\n' "${o[@]}" | tac))
 for a in "${o[@]}"; do bash pipe.sh $a $r $out || exit 1; rm -rf pipe/$a; done; done; echo PIPEDONE
