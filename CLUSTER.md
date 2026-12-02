To access the cluster, use: 

ssh dyb587@login.ood.huit.harvard.edu

Then, to use a GPU, use srun:
srun -p gpu --gres=gpu:1 -c 8 --pty bash

For a CPU, use srun as well:
srun -p general -c 8 --mem=16G --pty bash

There are many flags you can use to customize your request. 

More specific information on the tools available to you and how to access them are available in the labs directory. 