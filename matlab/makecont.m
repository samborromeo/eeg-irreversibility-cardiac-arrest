function cont_eeg = makecont(data)
%MAKECONT  Concatenate epochs in time.
%   cont_eeg = makecont(data) turns epoched EEG data (channels x samples x
%   epochs) into one continuous array (channels x samples*epochs) by placing
%   the epochs end to end in their stored order. Equivalent to
%   reshape(data, size(data, 1), []).

cont_eeg = [];
for i = 1:size(data, 3)
    cont_eeg = [cont_eeg data(:, :, i)]; %#ok<AGROW>
end
end
