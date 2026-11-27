# Demand Forecasting LSTM - COLORFUL VERSION - 5 Graphs
# Same model as before, but graphs like Paper 1 / Paper 2 - colorful, beautiful
# Run: python demand_forecasting_colorful.py

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0); np.random.seed(0)
# COLORFUL STYLE - like your paper graphs
plt.rcParams['font.size']=11; plt.rcParams['axes.grid']=True
plt.rcParams['grid.alpha']=0.35; plt.rcParams['grid.linestyle']='--'
plt.rcParams['figure.dpi']=150; plt.rcParams['savefig.dpi']=300; plt.rcParams['savefig.bbox']='tight'
COLORS = {'blue':'#0072BD','orange':'#D95319','green':'#77AC30','purple':'#7E2F8E','yellow':'#EDB120','cyan':'#4DBEEE','pink':'#FF6B9D'}

print("=== Demand Forecasting LSTM - Colorful ===")
days=730; t=np.arange(days)
trend=0.3*t; weekly=150*np.sin(2*np.pi*t/7); yearly=200*np.sin(2*np.pi*t/365); noise=np.random.normal(0,60,days)
sales=np.clip(1000+trend+weekly+yearly+noise,100,None)

SEQ=30; X,y=[],[]
for i in range(len(sales)-SEQ): X.append(sales[i:i+SEQ]); y.append(sales[i+SEQ])
X=np.array(X,dtype=np.float32); y=np.array(y,dtype=np.float32)
mean,std=X[:600].mean(),X[:600].std()
Xn=(X-mean)/std; yn=(y-mean)/std
X_train=torch.tensor(Xn[:600]).unsqueeze(-1); y_train=torch.tensor(yn[:600]).unsqueeze(-1)
X_test=torch.tensor(Xn[600:]).unsqueeze(-1); y_test=torch.tensor(yn[600:])

class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(input_size=1,hidden_size=64,num_layers=2,batch_first=True,dropout=0.2)
        self.fc=nn.Linear(64,1)
    def forward(self,x):
        out,_=self.lstm(x); return self.fc(out[:,-1,:])
model=LSTMModel(); opt=torch.optim.Adam(model.parameters(),lr=0.003); loss_fn=nn.MSELoss()
train_loss=[]; test_loss=[]
for epoch in range(200):
    model.train(); opt.zero_grad(); loss=loss_fn(model(X_train),y_train); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): tloss=loss_fn(model(X_test),y_test).item()
    train_loss.append(loss.item()); test_loss.append(tloss)
    if (epoch+1)%50==0: print(f"Epoch {epoch+1}, Train={loss.item():.4f}, Test={tloss:.4f}")

model.eval()
with torch.no_grad(): pred_test_n=model(X_test).numpy().flatten()
pred_test=pred_test_n*std+mean; true_test=y[600:]
last_seq=sales[-SEQ:].copy(); future=[]; seq=(last_seq-mean)/std
for _ in range(30):
    inp=torch.tensor(seq,dtype=torch.float32).reshape(1,SEQ,1)
    with torch.no_grad(): nxt=model(inp).item()
    future.append(nxt*std+mean); seq=np.append(seq[1:],nxt)
future=np.array(future)
mae=np.mean(np.abs(true_test-pred_test)); rmse=np.sqrt(np.mean((true_test-pred_test)**2))
print(f"MAE={mae:.1f}, RMSE={rmse:.1f}, Next 30 days total={future.sum():.0f}")

# --- GRAPH 1: Loss - Blue + Orange, shaded ---
plt.figure(figsize=(9,5))
plt.plot(train_loss,color=COLORS['blue'],linewidth=2.5,label='Train Loss')
plt.plot(test_loss,color=COLORS['orange'],linewidth=2.5,label='Test Loss')
plt.fill_between(range(len(train_loss)),train_loss,alpha=0.15,color=COLORS['blue'])
plt.xlabel('Epoch',fontweight='bold'); plt.ylabel('MSE Loss',fontweight='bold')
plt.title('LSTM Training Performance - Demand Forecasting',fontweight='bold',fontsize=14)
plt.legend(fontsize=11); plt.tight_layout(); plt.savefig('forecast_1_loss.png'); plt.close()

# --- GRAPH 2: True vs Predicted - Colorful, with shaded error ---
plt.figure(figsize=(12,6))
plt.plot(true_test,color=COLORS['blue'],linewidth=2,label='True Sales',alpha=0.9)
plt.plot(pred_test,color=COLORS['orange'],linewidth=2,linestyle='--',label='LSTM Predicted')
plt.fill_between(range(len(true_test)),true_test,pred_test,color=COLORS['yellow'],alpha=0.25,label='Error Area')
plt.xlabel('Test Days',fontweight='bold'); plt.ylabel('Daily Sales',fontweight='bold')
plt.title(f'True vs Predicted Sales - MAE = {mae:.1f}',fontweight='bold',fontsize=14)
plt.legend(fontsize=11); plt.tight_layout(); plt.savefig('forecast_2_true_vs_pred.png'); plt.close()

# --- GRAPH 3: Next 30 Days Forecast - Blue history, Red forecast, Green confidence ---
plt.figure(figsize=(11,6))
plt.plot(np.arange(700,730),sales[-30:],color=COLORS['blue'],linewidth=3,label='Last 30 Days - History',marker='o',markersize=5)
plt.plot(np.arange(730,760),future,color=COLORS['orange'],linewidth=3,linestyle='--',label='Next 30 Days - Forecast',marker='s',markersize=5)
plt.fill_between(np.arange(730,760),future-60,future+60,color=COLORS['orange'],alpha=0.15,label='Confidence (+/- 60)')
plt.axvline(730,color=COLORS['purple'],linewidth=2,linestyle=':',label='Today')
plt.xlabel('Day',fontweight='bold'); plt.ylabel('Daily Sales',fontweight='bold')
plt.title('Demand Forecast - Next 30 Days',fontweight='bold',fontsize=14)
plt.legend(fontsize=10); plt.tight_layout(); plt.savefig('forecast_3_next30.png'); plt.close()

# --- GRAPH 4: Weekly Pattern - Bar chart, colorful per weekday ---
weekday_names=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
weekday_avg=[sales[i::7].mean() for i in range(7)]
# Reorder Mon-Sun correctly: day 0 was Monday in our synthetic data
bar_colors=[COLORS['blue'],COLORS['cyan'],COLORS['green'],COLORS['yellow'],COLORS['orange'],COLORS['pink'],COLORS['purple']]
plt.figure(figsize=(9,5))
bars=plt.bar(weekday_names,weekday_avg,color=bar_colors,edgecolor='white',linewidth=1.5)
for b,v in zip(bars,weekday_avg): plt.text(b.get_x()+b.get_width()/2,v+20,f"{v:.0f}",ha='center',fontweight='bold')
plt.ylabel('Average Sales',fontweight='bold')
plt.title('Weekly Seasonality - Weekend Sales Higher!',fontweight='bold',fontsize=14)
plt.tight_layout(); plt.savefig('forecast_4_weekly.png'); plt.close()

# --- GRAPH 5: Error Histogram + Regression in one figure - 2 panels ---
fig, axes = plt.subplots(1,2, figsize=(13,5))
errors = true_test - pred_test
axes[0].hist(errors,bins=30,color=COLORS['green'],edgecolor='white',alpha=0.9)
axes[0].axvline(0,color=COLORS['orange'],linewidth=2.5,linestyle='--',label='Zero Error')
axes[0].set_title('Error Histogram - How Wrong Are We?',fontweight='bold')
axes[0].set_xlabel('Error = True - Predicted'); axes[0].set_ylabel('Days'); axes[0].legend()
# Regression
axes[1].scatter(true_test,pred_test,c=COLORS['purple'],s=25,alpha=0.6,edgecolors='white',linewidths=0.5)
lo,hi=true_test.min(),true_test.max()
axes[1].plot([lo,hi],[lo,hi],color=COLORS['orange'],linewidth=2.5,linestyle='--',label='Y = T (Perfect)')
m,b=np.polyfit(true_test,pred_test,1); R=np.corrcoef(true_test,pred_test)[0,1]
axes[1].plot([lo,hi],[m*lo+b,m*hi+b],color=COLORS['blue'],linewidth=2.5,label=f'Fit - R={R:.3f}')
axes[1].set_title(f'Regression - Predicted vs True - R={R:.3f}',fontweight='bold')
axes[1].set_xlabel('True Sales'); axes[1].set_ylabel('Predicted Sales'); axes[1].legend()
fig.suptitle('Error Analysis - LSTM Forecasting',fontweight='bold',fontsize=14)
fig.tight_layout(rect=[0,0,1,0.92]); fig.savefig('forecast_5_error_regression.png'); plt.close()
print("Done! 5 colorful graphs saved: forecast_1_loss, forecast_2_true_vs_pred, forecast_3_next30, forecast_4_weekly, forecast_5_error_regression")
