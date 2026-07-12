import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.ticker import PercentFormatter


plt.rcParams.update({'font.size': 18})
plt.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42


gai_ir = np.load('gai2p_ir_data.npy')
gai_rmse = np.load('gai2p_nuscenes_rmse_data.npy')
gai_rmse = gai_rmse[0]

print(gai_ir.shape, gai_rmse.shape)
print(gai_rmse.max())
x = np.arange(1, 10.2, 0.2)

plt.figure()  
plt.xlim((1, 10))
plt.ylim((0, 100))
plt.xticks(range(1, 11))
plt.xlabel("Threshold (pixel)")     
plt.ylabel("Inlier Ratio (%)")        

plt.plot(x, gai_ir[5:] * 100, label='GAI2P')
plt.legend()
plt.tight_layout() 
plt.savefig('ir_kitti.png', dpi=600)
plt.close()
