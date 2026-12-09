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

%% Plotting the magnitude of the FFT 

for i=1:3:length(EKG_Data)
figure;
for j=1:3
Fs_FFT= EKG_Data(i+j-1).Fs;
N=length(EKG_Data(i+j-1).signal(1:1000,1));       
f = (-N/2:N/2-1) * (Fs_FFT/N);

Arr=fftshift(fft(EKG_Data(i+j-1).signal(1:1000,1)));
subplot(3,1,j);
plot(abs(Arr)); 
title(['FFT',' ',EKG_Data(i+j-1).name]); 
xlabel('Frequency, Hz');

end
end

%% Plotting Scalogram 

for i=1:2:length(EKG_Data)
figure;
for j=1:2
    Fs_scalog= EKG_Data(i+j-1).Fs;
    [WTx, fr] = cwt(EKG_Data(i+j-1).signal(1:1000), 'morse', Fs_scalog); 
    scalog = abs(WTx).^2;
    linear_freq = min(fr):max(fr);  % linear frequency axis
    linear_scalog = interp1(fr, scalog, linear_freq, 'makima');
    subplot(2,1,j);


    imagesc(1:size(scalog,2), linear_freq, linear_scalog);
    title(['Scalogram',' ',EKG_Data(i+j-1).name]); 
    axis xy;
    colormap jet;
    colorbar;
end 
end

