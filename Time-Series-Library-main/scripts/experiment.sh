#!/bin/bash
source ./scripts/trainfunc.sh
for i in 0 
do
    train classification sex $i
    # train regression age $i
    train regression IQ $i
done