%% Loading all preprocessing data 
% Obtains all preprocessing data from the SampleData folder
proj=pwd; % path in which project is located in 
sam_data=fullfile(proj, 'SampleData'); % Obtaining path to the sample data folder


datafolder= dir(sam_data); % Access inside the sample data folder 
datafolder = datafolder(~ismember({datafolder.name}, {'.', '..'})); % Keeps folders that have EKG data  
filepaths = fullfile(sam_data, {datafolder.name}); % Creates the folder path for each EKG signal

% Storing and Loading EKG Data 
EKG_Data = struct();

for i=1:length(filepaths)
    
    % EKG signal name (100, 101, 102, etc)
    EKG_Sig= datafolder(i).name;
    cd(filepaths{i});

    % Reading EKG signals 
    [signal, Fs, time]= rdsamp(EKG_Sig);
  
    EKG_Data(i).name = EKG_Sig;
    EKG_Data(i).signal = signal;
    EKG_Data(i).Fs = Fs;
    EKG_Data(i).time = time;
end
% Restore the original working directory after loading all records
cd(proj);


%% Plot EKG Original Signal 

for i=1:3:length(EKG_Data)
figure;
for j=1:3
subplot(3,1,j);
plot(EKG_Data(i+j-1).signal(1:1000,1)); 
title(['Original Signal',' ',EKG_Data(i+j-1).name]); 

end
end

%% R-R Interval Features

Fs=360; % sampling freq in Hz

for i=1:length(EKG_Data)

signal= EKG_Data(i).signal(:,1);
L=length(signal);
t=linspace(0,L-1,L)/Fs; 

% Detecting R Peaks 
R_local= detect(signal, Fs); % find  r peaks 
R_peaks=signal(R_local); % reads signal value at each peak and provides the height of each r-peak 
Peak_time=t(R_local); % provides the time in sec of each peak 
dRlocal=diff(Peak_time); % Subtracts each r-peak to obtain RR interval

% EKG: name of the signal from the sample data 
% Peaks: the number of r peaks in the whole signal
% Mean: is the average of all rr-intevals across the sample 
% Standard deviation: meausres how far out the rr intervals are with
% respect to the mean. Smaller the deviation the steadier the rhythm is
% and larger deviation is irregular rhythm. 
% Median: puts the rr-intervals in order and obtains the middle number.
% That middle number gets compared to the mean. If the mean is larger,
% longer gaps between each peak, missing peaks. Smaller mean false
% r-peaks that were marked. If the mean and median are close in range
% no outliers.

EKG_RR= {'EKG', 'Peaks', 'Mean', 'std', 'Median'};
RR= table(string(EKG_Data(i).name), numel(R_local),...
    mean(dRlocal), std(dRlocal), median(dRlocal),...
    'VariableNames', EKG_RR);
disp(RR) % displays the table 

% Plotting the signals 
figure;
plot(t, signal, 'b');
hold on;

plot(Peak_time, R_peaks, 'ro', 'MarkerSize', 6);

xlabel('Time (s)');
ylabel('Amplitude');
title(['EKG Signal - ', char(string(EKG_Data(i).name))]);

legend('EKG Signal', 'R-Peaks');
xlim([0 10]);
grid on;
hold off;
end

% Detects R-Peaks 
function R=detect(x, Fs)
n= Fs/2; %Nyquist freq
x=x(:);
% Characteristics of EKG signal 
low_pass=35; % Hz % Cutoff Frequency range for QRS structure ranges around 8-50Hz
width=80; % ms % Duration of a QRS ranges from 60 to 100 ms 
s=0.6; % Size cut off at 60%. Peak has to be 60% as big as the other peaks or it will be considered noise or a T-wave
low_size=0.35; % Low size cutoff if an beats that are missed 

% Adding a low pass filter for to decrease noise on raw ecg signals
[b,a]= butter(2, low_pass/n);
filter_sig=filtfilt(b,a,x); % applies the low pass filter 

% Narrow spikes in postive direction 
% converts the sample from miliseconds to number of samples 
win= round(width/1000.*Fs); 
baseline= movmax(movmin(filter_sig, win), win); % Removes narrow waves and keeps T-waves
narrow= filter_sig - baseline; % Eliminates the T-waves only leaving R-waves present 

[~, peak,  wd, pr]=findpeaks(narrow, 'MinPeakDistance', round(0.30.*Fs));
mask= wd<=60./1000*Fs; % accetable peaks 
c_pk= peak(mask); % Location of peaks that meet width requirement
c_pr=pr(mask); % Prominence of accepted peaks 

ref=zeros(size(c_pk));
for j=1:numel(c_pk)
    % Sorting peak sizes 
    ref(j)=prctile(c_pr(abs(c_pk-c_pk(j))<10.*Fs), 90);
end
R_final= c_pk(c_pr>s.*ref); % Provides R peak locations 

% Checks to make sure that it takes into account any beats that were missed

for sweep =1:2
    rr=diff(R_final);
    add=[];

   for i=1:numel(rr)
    local=median(rr(max(1, i-8): min(numel(rr), i+8)));
    if rr(i)>1.6*local
        % These provide the regions that avoid t-waves after the QRS
        % structure and beats near the structure. 
        low=R_final(i)+round(0.4.*local);
        high=R_final(i+1)-round(0.4.*local);
        idx= find(c_pk>low & c_pk<high & c_pr>low_size.*ref);

     if ~isempty(idx)
         [~,j]=max(c_pr(idx));
         add(end+1, 1)=c_pk(idx(j));
     end 
    end
   end 
   R_final = unique([R_final(:); add]); % detects R-peaks only once, removes any that are duplicated 
end 


% Refine locations of R-peaks 

for k=1:numel(R_final)
    a=max(1, R_final(k)-round(0.04.*Fs)); % before detecting R-peaks 
    b=min(numel(x), R_final(k)+round(0.10.*Fs)); % after detecting R-peaks 

    [~, mx]=max(x(a:b)); % max point in the window
    R_final(k)=a+mx-1;

end
R_final=unique(R_final);

% Evaluating wide beats 
cf=25; % cutoff frequency 
[bw,aw]= butter(2, cf./(Fs/2));
filter_sig_w=filtfilt(bw,aw,x); % applies the low pass filter 


win2= round(0.8.*Fs); 
baseline2= movmedian(filter_sig_w, win2); 
wide= filter_sig_w - baseline2; % Eliminates the T-waves only leaving R-waves present 
y=gradient(filter_sig_w).*Fs;

[~, peak_w,  ~, pr_w]=findpeaks(wide , 'MinPeakDistance', round(0.30.*Fs));
ref2=0*peak_w;
%zeros(size(peak_w));
for m=1:numel(peak_w)
    % Sorting peak sizes 
    ref2(m)=prctile(pr_w(abs(peak_w-peak_w(m))<10.*Fs), 90);
end
R_wide=peak_w(pr_w>0.6.*ref2);

add=[];

   for p=1:numel(R_wide)

        if min(abs(R_final-R_wide(p))) <= round(0.30.*Fs)
            continue;
        end
        if max(y(max(1,R_wide(p)-round(0.12.*Fs)):R_wide(p)))<15
            continue;
        end

    a=max(1, R_wide(p)-round(0.04.*Fs)); % before detecting R-peaks 
    b=min(numel(x), R_wide(p)+round(0.10.*Fs)); % after detecting R-peaks 

    [~, mx]=max(x(a:b));
    add(end+1, 1)= a+mx-1;
   end
   R_final=unique([R_final(:); add]);
   R=R_final;
end
