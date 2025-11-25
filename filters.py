import argparse
import sys
import math
import pandas as pd
import os

class Filters(object):
    def __init__(self, motion_name, joint_information, motion_settings):
        self.motion_name = motion_name
        self.epsilon = 1e-6                         # Value close to zero to avoid special cases with math functions
        self.motion_settings = motion_settings      # Settings for motions: {'Name' : ['Body Area', 'WMA Weights', 'BLF Parameters']}
        self.joint_information = joint_information  # Joint information: {'Name': [Max Speed, Lowest Angle Value, Highest Angle Value]}
        self.blf_warning = False                    # Print warning if motion name isn't registered
        self.wma_warning = False                    # Print warning if motion name isn't registered

    # Bilateral Rotational Filter
    def compute_w(self, T):
        n = len(T)
        w = [0] * n
        for i in range(n - 1):
            if abs(T[i]) < self.epsilon:
                w[i] = math.log(abs(T[i + 1]) + self.epsilon)
            else:
                w[i] = math.log(abs((T[i] ** -1) * (T[i + 1])) + self.epsilon)
        return w

    # Check if there are enough values for k
    def blf(self, T, **kwargs):
        if not {'k', 'sigma_g', 'sigma_t'} <= kwargs.keys():
            # If a motion's values haven't been registered, use default values and print warning
            try:
                k = self.motion_settings[self.motion_name]['blf']['k']
                sigma_g = self.motion_settings[self.motion_name]['blf']['sigma_g']
                sigma_t = self.motion_settings[self.motion_name]['blf']['sigma_t']
            except KeyError:
                k = 3                   # Value range
                sigma_t = 1.0           # Neighbouring value influence (Higher value = other values have higher influence)
                sigma_g = 1.5           # Value similarity influence (Higher value = other values with higher difference have higher influence)
                self.blf_warning = True
        else:
            k = kwargs['k']
            sigma_g = kwargs['sigma_g']
            sigma_t = kwargs['sigma_t']
        # T = T[k:-k]                     # Only use window in k range
        n = len(T)
        k_range = range(-k, k + 1)

        # w_values = self.compute_w(T)
        w_values = [0] * n
        for i in range(n - 1):
            if abs(T[i]) < self.epsilon:
                w_values[i] = math.log(abs(T[i + 1]) + self.epsilon)
            else:
                w_values[i] = math.log(abs((T[i] ** -1) * (T[i + 1])) + self.epsilon)
        T_bar = [0] * n

        for i in range(n):
            m_values = [0] * len(k_range)
            b_values = [0] * len(k_range)

            for r in k_range:
                spacial_difference = math.exp(-abs(r) / (2 * sigma_t ** 2))
                intensity_difference = math.exp(-abs(i - (i + r)) / (2 * sigma_g ** 2))
                m_values[r] = spacial_difference * intensity_difference
            m_values = [m / sum(m_values) for m in m_values]
            
            for j, r in enumerate(k_range):
                if -k <= r < 0:
                    b_values[j] = sum(m_values[j] for j in range(-k, r))
                elif 0 <= r < k:
                    b_values[j] = sum(m_values[j] for j in range(r + 1, k + 1))

            T_bar[i] = T[i] * math.exp(sum(b * w for b, w in zip(b_values, w_values[i - k: i + k + 1])))

        return T_bar

    # Weighted Moving Average filter
    def wma(self, data, **kwargs):
        try:
            weights = self.motion_settings[self.motion_name]['wma']
        except KeyError:
            try:
                if len(kwargs['weights']) < 2:
                    weights = kwargs['weights']
                else:
                    raise ValueError
            except (KeyError, ValueError) as _:
                weights = [1, 2, 4]
                self.wma_warning = True
                
        temp_data = [0 for _ in range(data.__len__() - (weights.__len__() - 1))]
        divisor = 0

        for i in range(0, weights.__len__()):
            divisor = divisor + weights[i]

        for i in range(weights.__len__() - 1, data.__len__()):
            quotient = 0
            for j in range(i-(weights.__len__()-1), i+1):
                quotient = quotient + (data[j] * weights[j + (weights.__len__()-1)-i])
            temp_data[i - weights.__len__()+1] = quotient/divisor
            
        data[len(weights)-1:] = temp_data
        
        return data

    # Limit the movement and speed of movements 
    def move_limiter(self, in_data, name, time):
        data = in_data[:]
        for i in range(1, len(data)):
            # If joint is moving too fast, reassign angles by an acceptable amount
            if (data[i] - data[i-1])/(time[i] - time[i-1]) > ((self.joint_information[name][0])  * (math.pi/180)):
                data[i] = data[i-1] + (((time[i] - time[i-1])) * ((self.joint_information[name][0])  * (math.pi/180)))
            elif (data[i] - data[i-1])/(time[i] - time[i-1]) < -((self.joint_information[name][0])  * (math.pi/180)):
                data[i] = data[i-1] - ((time[i] - time[i-1]) * ((self.joint_information[name][0]))  * (math.pi/180))
            
            # If joint is outside of range, reassign to min/max range bounds
            if data[i] < self.joint_information[name][1]:
                data[i] = self.joint_information[name][1]  
            if data[i] > self.joint_information[name][2]:
                data[i] = self.joint_information[name][2]
                
        return data