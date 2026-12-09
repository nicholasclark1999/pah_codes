#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  1 12:40:43 2024
Modified exrensively on Sat Sep 27 10:27:00 2025 over spain

@author: nclark

"""

'''
RECENT CHANGES
'''



# made remove_nans fully handle nirspec detector gaps, 
# added a nirspec_scorched_earth kwarg that makes all possible vals in here 0 instead of a rolling empty region
# made anchor_points arg 3d always
# made regrid able to handle errors
# made calc_cont spline able to handle anchor cubs where they are specified, update single pixels, support for global cont

# added smooth_spectra method



'''
TO DO
'''

# make error array a dictionary like integrals
# investigate importing Unit and Unit as u

'''
IMPORTING MODULES
'''



# standard stuff
import numpy as np
import random
from scipy.integrate import simpson
import copy

# used for fits file handling
from astropy.io import fits

# needed for fringe remover
import pickle 
from astropy.units import Unit

# needed for unit_changer
import astropy.units as u

# needed for region function
import regions
from astropy.wcs import wcs

# needed for smoothing
from scipy.signal import savgol_filter

# warning supression
import warnings
from astropy.utils.exceptions import AstropyWarning
warnings.simplefilter('ignore', category=AstropyWarning)

# importing pah_codes
import PAHFunctions as pahf

new = np.newaxis



####################################################################



'''
FUNCTIONS
'''



class DataCube:
    """
    Dedicated class for PAH analysis

    Parameters
    ----------
    fits_file : string
        The local file location of the fits file the data cube.
    wavelengths : numpy.ndarray
        wavelength array ascociated with spectrum, implicit units of microns.
    original_data : numpy.ndarray
        The values of the spectrum, in JWST index format (wavelength first), not modified.
    data : numpy.ndarray
        The values of the spectrum, in JWST index format (wavelength first), can have emission lines removed.
    error : numpy.ndarray
        Errors of the spectrum from the JWST pipeline, in JWST index format (wavelength first).
    header : dict
        ext 1 JWST header.
    instrument_header : dict
        ext 0 JWST header.
    shape : tuple of ints
        the y and x length corresponding to data, in the JWST format (w,y,x).
    overlap : list of ints
        overlap array populated whenever data stitching occurs.
    fov_mask : numpy.ndarray
        2d array specifying what indices to consider for.
    """
    
    def __init__(self,
                 fits_file,
                 wavelengths,
                 original_data,
                 data,
                 error,
                 header,
                 instrument_header,
                 shape,
                 overlap,
                 fov_mask):
        
        self.fits_file = fits_file
        self.wavelengths = wavelengths
        self.original_data = original_data
        self.data = data
        self.error = error
        self.header = header
        self.instrument_header = instrument_header
        self.shape = shape
        self.overlap = overlap
        self.fov_mask = fov_mask
        
        
        
    @staticmethod
    def initiate_fits(fits_file):
        """
        Static method used to generate a DataCube object from a fits file.

        Parameters
        ----------
        fits_file : string
            The local file location of the fits file of the data cube.

        Returns
        -------
        DataCube : DataCube
            An instance of the DataCube object.
        """
        
        #load in the data
        with fits.open(fits_file) as hdul:
            header = hdul[1].header
            instrument_header = hdul[0].header

            data = hdul[1].data
            error = hdul[2].data

        original_data = np.copy(data)
        
        
        #wavelength data from header
        number_wavelengths = header["NAXIS3"]
        wavelength_increment = header["CDELT3"]
        wavelength_start = header["CRVAL3"]
        ref_pix = header['CRPIX3'] # reference pixel value, usually 1
        
        wavelengths = (np.arange(number_wavelengths) + ref_pix - 1) * wavelength_increment + wavelength_start
            
        # determining shape from number of dimensions  
        shape = data.shape
        dim = data.ndim
        if dim == 3:
            array_y = shape[1]
            array_x = shape[2]
        else:
            array_y = 1
            array_x = 1
            
        #standardized shape
        shape = np.array([array_y, array_x])
        
        # defining overlap list for if stitching occurs
        overlap = []
        
        # determining where fov is based on NaNs
        fov_mask = np.ones((array_y, array_x))
        where_are_NaNs = np.isnan(data[0]) 
        fov_mask[where_are_NaNs] = 0
        
        return DataCube(fits_file, wavelengths, original_data, data, error, header, instrument_header, shape, overlap, fov_mask)
    
    
    
    @staticmethod
    def initiate_txt(fits_file): 
        """
        Static method used to generate a DataCube object from a txt file, intended for greg's 1d spectra 
        that contain wavelengths, flux, errors and segment number.

        Parameters
        ----------
        fits_file : string
            The local file location of the txt file of the data spectra.

        Returns
        -------
        DataCube : DataCube
            An instance of the DataCube object.
        """

        #load in the data
        image_file = np.loadtxt(fits_file, unpack=True)
        
        #header data, unused here
        header = 'unused'
        
        # instrument header, unused here
        instrument_header = 'unused'
        
        #extracting image data
        data = image_file[1]
        data = data[:, np.newaxis, np.newaxis]

        original_data = np.copy(data)
        
        # error may or may not exist
        try:
            error = image_file[2]
            error = error[:, np.newaxis, np.newaxis]
        except:
            error = np.zeros(data.shape)

        #making wavelength array, in micrometers
        wavelengths = image_file[0]
       
        # determining shape from number of dimensions  
        shape = data.shape
        dim = data.ndim
        if dim == 3:
            array_y = shape[1]
            array_x = shape[2]
        else:
            array_y = 1
            array_x = 1
            
        #standardized shape
        shape = np.array([array_y, array_x])
        
        # defining overlap list for if stitching occurs
        overlap = []
        
        # determining where fov is based on NaNs, unused here
        fov_mask = 'unused'
        
        return DataCube(fits_file, wavelengths, original_data, data, error, header, instrument_header, shape, overlap, fov_mask)
        
        
        
    def replace_nan(self, nirspec=None, nirspec_scorched_earth=False):
        """
        replaces the nans of a datacube, while leaving the edge nans intact. Nans are replaced with the 
        data that comes immediately before, assuming that data with a large gap of nans in the data has 
        other issues as well.

        Parameters
        ----------
        nirspec : int, optional
            Nirspec spectra have a gap, so a range of indices are ignored where the gap occurs.
        nirspec_scorched_earth : bool, optional
            if True, all nirspec vals in the problem range are 0, instead of just the nans.
        """
        
        data = np.copy(self.data)
        
        N = len(data[:,0,0])
        where_are_nans = np.isnan(data) 
        edge = where_are_nans[0]
        
        if nirspec is not None:
            # gap is depends on IFU grating filter combo, use largest possible gap extent, just in case
            # segment 1, g140h-f100lp (1.4078-1.4858)
            if nirspec == 1: 
                lower = 1860
                upper = 2200
            # segment 2, g235h-f170lp (2.3607-2.4915)
            elif nirspec == 2: 
                lower = 1760
                upper = 2110
            # segment 3, g395h-f290lp (3.9828-4.1809) 
            elif nirspec == 3: 
                lower = 1670
                upper = 2010
            # segment not specified, so can accompdate all gaps at the cost of discarding more data
            else: 
                lower = 1670
                upper = 2200
            
            # if good data in the gap region is kept, or if it is all removed
            if nirspec_scorched_earth == True: 
                for i in range(lower, upper):
                    # not edge, ~ operator because edge is bool
                    data[i][~ edge] = 0 
            else:
                for i in range(lower, upper):
                    where_are_nans_nirspec = np.isnan(data[i]) 
                    # make 0 only if data[i] is nan, and data[0] is not nan (AND NOT, & ~ operator)
                    data[i][where_are_nans_nirspec & ~ edge] = 0
                    
                    # remove this nan from overall consideration
                    where_are_nans[i][where_are_nans_nirspec & ~ edge] = False

            for y, x in ((y, x) for y in range(self.shape[0]) for x in range(self.shape[1])):
                if any(where_are_nans[:,y,x]) == True and edge[y,x] == False:
                    for i in range(1, N):
                        if where_are_nans[i,y,x] == True and data[i,y,x] != 0:
                            data[i,y,x] = data[i-1,y,x]

        else:
            for y, x in ((y, x) for y in range(self.shape[0]) for x in range(self.shape[1])):
                if any(where_are_nans[:,y,x]) == True and edge[y,x] == False:
                    for i in range(1, N):
                        if where_are_nans[i,y,x] == True:
                            data[i,y,x] = data[i-1,y,x]
                        
        self.data = data
        
        
        
    def trim_fov(self, region_file, original_data=False):
        """
        replaces noisy edge pixels with nans, using a provided region file generated in ds9.
        does not trim original_data by default. 
        
        Parameters
        ----------
        region_file : string
            file location of the region file.
        original_data : boolean
            whether to also trim the original data.
        """     
        
        data = self.data
        error = self.error
        
        # turning region file into numpy array of same spatial shape as data
        region = regions.Regions.read(region_file, format='ds9')
        fits_cube = fits.open(self.fits_file)
        w = wcs.WCS(fits_cube[1].header).dropaxis(2)
        regmask = region[0].to_pixel(w).to_mask(mode='subpixels', subpixels=1).to_image(shape=self.shape)
        
        # nan instead of 0 outside region
        regmask[regmask == 0] = np.nan
    
        # updating data 
        data = regmask[np.newaxis, :, :]*data
        error = regmask[np.newaxis, :, :]*error
        
        self.data = data
        self.error = error
        
        if original_data == True:
            original_data = self.original_data
            original_data = regmask[np.newaxis, :, :]*original_data
            self.original_data = original_data

    

    def mask_line(self, wave_list, tight=False):
        """
        Wrapper for line_replacement, intended to remove isolated emission and
        absorption lines. Replaces data argument.

        Parameters
        ----------
        wave_list : numpy.ndarray
            Nx2 array, specifying the beginning and end of each emission line.
        tight : Bool
            if True, uses the specified flux value of the wavelength instead of a median. Intended for 
            tricky regions with dense lines.
        """
        
        wavelengths = self.wavelengths
        data = self.data
        
        new_data = pahf.line_replacement(wavelengths, data, wave_list, tight=tight)
        self.data = new_data
        
        
        
    def smooth_spectra(self, window_size, poly=3, smooth_range=[(0, 0)], careful_replace=False, nirspec=None):
        """
        Savgol smoothing method applied over the spectral dimension of the data cube. 

        Parameters
        ----------
        window_size : int
            length of the window used in the filter, bigger values are more smooth, must be smaller than data length.
        poly : int
            polynomial order to be used
        smooth_range : list of tuples
            if the whole data range is not used, the tuple of start, end is given. Needs to be larger than window_size.
            (0, x) starts at beginning of range to x, (x, 0) starts at x and goes to end of data. Multiple tuples can
            be specified if need be, for example to smooth the beginning and ending range but not the middle.
        careful_replace : bool
            filter uses a special fit to deal with replacing the first and last window_length//2 data points. 
                If True, the filter is applied an extra window // 2 at the beginning and end, so this extra data is
                used instead of a polynomial fit, makes the transition at the boundary a better fit.
                
        nirspec : int, optional
            ensures the smoothing does not consider the gap, works best if all data in the gap range was removed previously.
        """
        
        wavelengths = self.wavelengths
        data = self.data
        
        N = len(wavelengths)
        
        if nirspec is not None:
            # gap is depends on IFU grating filter combo, use largest possible gap extent, just in case
            # segment 1, g140h-f100lp (1.4078-1.4858)
            if nirspec == 1: 
                nl_ind = 1860
                nu_ind = 2200
            # segment 2, g235h-f170lp (2.3607-2.4915)
            elif nirspec == 2: 
                nl_ind = 1760
                nu_ind = 2110
            # segment 3, g395h-f290lp (3.9828-4.1809) 
            elif nirspec == 3: 
                nl_ind = 1670
                nu_ind = 2010
            # segment not specified, so can accompdate all gaps at the cost of discarding more data
            else: 
                nl_ind = 1670
                nu_ind = 2200
        
        # determine what regions to smooth
        for m, tup_m in enumerate(smooth_range):
            lw, uw = tup_m
            l_ind = 0
            if lw != 0:
                l_ind = np.argmin(abs(wavelengths - lw))
            u_ind = N
            if uw != 0:
                u_ind =  np.argmin(abs(wavelengths - uw))
            # new set of indices to keep track of for careful replace
            if careful_replace == True:
                if l_ind == 0:
                    l_ind_sg = 0
                    l_bound = 0
                else:
                    l_ind_sg = max(0, l_ind - window_size)
                    l_bound = l_ind - l_ind_sg
                if u_ind == N:
                    u_ind_sg = N
                    u_bound = N + l_bound
                else:
                    u_ind_sg = min(N, u_ind + window_size)
                    u_bound = l_bound + u_ind - l_ind
                # print(l_bound, u_bound)
                # print(l_ind, u_ind)
                
                # yes careful_replace, yes nirspec
                if nirspec is not None:
                    # applying filter based on bounds with respect to gap
                    # both above gap or both below gap, no problem
                    if (u_ind_sg <= nl_ind) or (l_ind_sg >= nu_ind):
                        data_sg = savgol_filter(data[l_ind_sg : u_ind_sg], window_size, poly, axis=0)
                        data[l_ind : u_ind] = data_sg[l_bound : u_bound]
                    # bounds in the gap
                    elif (l_ind_sg > nl_ind and l_ind_sg < nu_ind):
                        data_sg = savgol_filter(data[nu_ind : u_ind_sg], window_size, poly, axis=0)
                        data[nu_ind : u_ind] = data_sg[: u_bound]
                    elif (u_ind > nl_ind and u_ind < nu_ind):
                        data_sg = savgol_filter(data[l_ind_sg : nl_ind], window_size, poly, axis=0)
                        data[l_ind : nl_ind] = data_sg[l_bound :]
                    # gap is in between bounds
                    else:
                        data_sg1 = savgol_filter(data[l_ind_sg : nl_ind], window_size, poly, axis=0)
                        data[l_ind : nl_ind] = data_sg1[l_bound :]
                        
                        data_sg2 = savgol_filter(data[nu_ind : u_ind_sg], window_size, poly, axis=0)
                        data[nu_ind : u_ind] = data_sg2[: u_bound]
                
                # yes careful_replace, no nirspec
                else:
                    data_sg = savgol_filter(data[l_ind_sg : u_ind_sg], window_size, poly, axis=0)
                    data[l_ind : u_ind] = data_sg[l_bound : u_bound]
        
        # no careful_replace, yes nirspec
        else:
            if nirspec is not None:
                # applying filter based on bounds with respect to gap
                # both above gap or both below gap, no problem
                if (u_ind <= nl_ind) or (l_ind >= nu_ind):
                    data[l_ind : u_ind] = savgol_filter(data[l_ind : u_ind], window_size, poly, axis=0)
                # bounds in the gap
                elif (l_ind > nl_ind and l_ind < nu_ind):
                    data[nu_ind : u_ind] = savgol_filter(data[nu_ind : u_ind], window_size, poly, axis=0)
                elif (u_ind > nl_ind and u_ind < nu_ind):
                    data[l_ind : nl_ind] = savgol_filter(data[l_ind : nl_ind], window_size, poly, axis=0)
                # gap is in between bounds
                else:
                    data[l_ind : nl_ind] = savgol_filter(data[l_ind : nl_ind], window_size, poly, axis=0)
                    data[nu_ind : u_ind] = savgol_filter(data[nu_ind : u_ind], window_size, poly, axis=0)
        
            # no careful_replace, no nirspec
            else:
                data[l_ind : u_ind] = savgol_filter(data[l_ind : u_ind], window_size, poly, axis=0)

        self.data = data

        
        
    def calc_cont_mbb(self, bb, bb_check, temp, amp, gamma):
        """
        generates a modified blackbody and performs a grid search to determing the best fit via least squares.
        Considers temperature and amplitude as seperate parameters to be specified, and allows for 
        check arrays where the mbb must not be greater than the data.

        Parameters
        ----------
        bb : numpy.ndarray
            array specifying the beginning and ending wavelengths of the flux that is averaged over for fitting.
        bb_check : numpy.ndarray
            beginning and ending wavelengths of the flux that is averaged over for verifying the fit stays less than the flux.
        temp : numpy.ndarray
            array of temperatures in kelvin to be considered.
        amp : numpy.ndarray
            array of amplitudes to consider, carry the units of the output data.
        gamma : float
            exponent in mbb controlling dust particle size distribution.
        """
        
        wavelengths = self.wavelengths
        data = self.data
        shape = self.shape
        
        size_case = len(bb[:, 0, 0])
        size_wave = len(bb[0, :, 0])
        
        size_wave_check = len(bb_check[0, :, 0])
        
        size_T = len(temp)
        size_A = len(amp)

        # will have a 4d object, index order case, wavelength, temp, amp
        size = (size_case, size_wave, size_T, size_A)
        size_check = (1, size_wave_check, size_T, size_A)
        
        # making input array and test arrays
        waves = (bb[: ,: ,0] + bb[: ,: ,1])/2
        waves_check =  (bb_check[:, :, 0] + bb_check[:, :, 1])/2

        wavecube = waves[:, :, new, new]*np.ones(size) *Unit('um')
        wavecube_check = waves_check[:, :, new, new]*np.ones(size_check) *Unit('um')

        tempcube = temp[new, new, :, new]*np.ones(size)*Unit('K')
        tempcube_check =  temp[new, new, :, new]*np.ones(size_check)*Unit('K')

        ampcube = amp[new, new, new, :]*np.ones(size)
        ampcube_check = amp[new, new, new, :]*np.ones(size_check)

        # calculating corresponding mbb for arrays
        mbb = pahf.modified_planck_wl(wavecube, tempcube, ampcube, gamma)
        mbb_check = pahf.modified_planck_wl(wavecube_check, tempcube_check, ampcube_check, gamma)

        # least squares test, and staying positive check
        meancube = pahf.mean_from_wave(wavelengths, data, shape, bb)
        meancube_check = pahf.mean_from_wave(wavelengths, data, shape, bb_check)

        # need to combine objects of  (case, wave, T, A) and (case, wave, y, x)
        least_squares = np.nansum(((mbb[:, :, new, new, :, :] - meancube[:, :, :, :, new, new])**2), axis=1)

        # need case shape to match least_squares shape
        check = meancube_check[0, :, :, :, new, new] - mbb_check[0, :, new, new, :, :]
        check = np.ones((size_case, size_wave_check, shape[0], shape[1], size_T, size_A))*check[new, :, :, :, :, :]

        # applying check, removing fits that go negative when they should be positive
        for i in range(size_wave_check):
            least_squares[check[:, i, :, :, :, :] < 0] = 1e10

        # finding best fit T and amp (dims 3 and 4)
        minT_ls = np.min(least_squares, axis=3)
        minA = np.argmin(minT_ls, axis=3)

        minA_ls = np.min(least_squares, axis=4)
        minT = np.argmin(minA_ls, axis=3)

        min_least_squares_all_case = np.ones((size_case, shape[0], shape[1]))
        optimal_vals_all_case = np.ones((size_case, shape[0], shape[1], 2))
        for i,j,k in ((i,j,k) for i in range(size_case) for j in range(shape[0]) for k in range(shape[1])): # this is a loop through a generator expression
            a = minT[i, j, k]
            b = minA[i, j, k]
            min_least_squares_all_case[i, j, k] = least_squares[i, j, k, a, b] 
            optimal_vals_all_case[i, j, k, 0] = temp[a]
            optimal_vals_all_case[i, j, k, 1] = amp[b]

        case_to_use = np.argmin(min_least_squares_all_case, axis=0)

        mbb_cont = np.ones((len(wavelengths), shape[0], shape[1]))
        best_wavecube = np.ones((size_wave, shape[0], shape[1]))
        best_meancube = np.ones((size_wave, shape[0], shape[1]))

        optimal_vals = np.ones((shape[0], shape[1], 2))
        for i, j in ((i, j) for i in range(shape[0]) for j in range(shape[1])):
            best_wavecube[:, i, j] = wavecube[case_to_use[i, j], :, i, j]
            best_meancube[:, i, j] = meancube[case_to_use[i, j], :, i, j]
            
            optimal_vals[i, j] = T, A = optimal_vals_all_case[case_to_use[i, j], i, j]
            mbb_cont[:, i, j] = pahf.modified_planck_wl(wavelengths*Unit('um'), T*Unit('K'), A, gamma)
        
        self.case_to_use = case_to_use
        self.best_wavecube = best_wavecube
        self.best_meancube = best_meancube
        self.dust_vals = optimal_vals
        self.mbb_cont = mbb_cont
        
        
        
    def calc_cont_spline(self, ap_file_loc, mbb_cont_sub=False, global_cont=False, global_cont_sub=False, update_pix=None):
        """
        wrapper function for spline continuum code.

        Parameters
        ----------
        ap_file_loc : string OR np.ndarray
            file location of the anchor point info file 
                OR array that would be loaded out of this file location.
       mbb_cont_sub : boolean 
           subtract mbb_cont from data before calculating spline_cont
       global_cont_sub : boolean 
           subtract global_spline_cont from data before calculating spline_cont
       update_pix : int tuple, optional
           if not None, the single index to update
        """
        
        wavelengths = self.wavelengths
        data = np.copy(self.data)
        
        # subtract mbb_cont if enabled
        if mbb_cont_sub == True:
            data -= self.mbb_cont
            
        # subtract global_spline_cont if enabled
        if global_cont_sub == True:
            data -= self.global_spline_cont
        
        # ap info type
        if isinstance(ap_file_loc, str) == True:
            # ap_file comes from txt file
            ap_file = np.loadtxt(
                ap_file_loc, 
                skiprows=1, 
                unpack=True)
        else:
            # ap_file is specified directly
            ap_file = np.copy(ap_file_loc)
        
        # file may have not specified ap_group
        if len(ap_file[:,0]) == 5:
            ap_x, ap_method, ext, ap_lb, ap_ub = ap_file
            ap_group = 0*ext
        else:
            ap_x, ap_method, ext, ap_lb, ap_ub, ap_group = ap_file
        
        # tidying up array dtype
        ext = ext.astype(np.int64)
        ap_group = ap_group.astype(np.int64)
        
        # check if updating a pixel
        if update_pix is not None:
            y_ind, x_ind = update_pix
            data = data[:,y_ind, x_ind][:,new,new]
            
        spline_cont, anchor_points = pahf.spline_from_anchor_points(
            wavelengths, 
            data, 
            ap_x, 
            ap_method=ap_method, 
            ext=ext, 
            ap_lb=ap_lb, 
            ap_ub=ap_ub,
            ap_group=ap_group)
        
        # save or update vals
        if global_cont == True:
            if update_pix is not None:
                self.global_spline_cont[:, y_ind, x_ind] = spline_cont[:,0,0]
                self.global_anchor_points[:, y_ind, x_ind] = anchor_points[:,0,0]
            else:
                self.global_spline_cont = spline_cont
                self.global_anchor_points = anchor_points
        else:
            if update_pix is not None:
                self.spline_cont[:, y_ind, x_ind] = spline_cont[:, 0, 0]
                self.anchor_points[:, y_ind, x_ind] = anchor_points[:, 0, 0]
                
                # make sure nothing went wrong
                if spline_cont[1000, 0, 0] == 0:
                    print(y_ind, x_ind)
                
            else:
                self.spline_cont = spline_cont
                self.anchor_points = anchor_points
        

    
    def calc_cont_linear(self, wave_list, tight=False, cont_sub=None):
        """
        Fits linear functions to data to serve as a continuum. Depending on dimensions
        of wave_list, either isolates well-behaved features from the complexes
        they are a part of using linear functions, with areas outside of specified 
        wavelength ranges are NaN. 
        Or, fits a series of linear functions over the entire wavelength range.

        Parameters
        ----------
        wave_list : numpy.ndarray
            Nx2 array, specifying the beginning and end of each linear function.
            Or, Nx1 array, specifying a series of linear continuum anchor points.
        tight : bool
            If True, uses a single y value for continuum instead of a median of surrounding values.
       cont_sub : NoneType
           If mbb, spline are in a string, they will be subtracted from the data.
        """
        
        wavelengths = self.wavelengths
        data = np.copy(self.data)
        
        # determining data to fit linear continuum to
        if cont_sub is not None:
            if 'mbb' in cont_sub:
                data -= self.mbb_cont
            if 'global' in cont_sub:
                data -= self.global_spline_cont
            if 'spline' in cont_sub:
                data -= self.spline_cont
        
        # calculating linear cont
        if wave_list.ndim == 2:
            linear_cont = pahf.line_replacement(wavelengths, data, wave_list, tight=tight, nan_for_data=True)
        
        else:
            # note linear_continuum rearranges wave_list and then inserts it into line_replacement
            linear_cont = pahf.linear_continuum(wavelengths, data, wave_list, tight=tight)
        
        self.local_cont = linear_cont
    
    
    
    def integrate( # XXX split up integration and max calc
            self, 
            feature_bounds, 
            feature_name=None,
            max_bounds=None, 
            cont_sub=None, 
            units='MJy', 
            no_neg=False):          
        """
        Converts units and then integrates a feature over the specified wavelength range.
        Also determines the max of this feature.

        Parameters
        ----------
        feature_bounds : tuple of floats
            beginning and ending wavelengths to be integrated over.
       feature_name : NoneType
           name of the feature being integrated, for if multiple are considered in succession.
        max_bounds : NoneType
            beginning and ending wavelengths to consider for max, if not none.
       cont_sub : NoneType
           If mbb, spline, or local are in a string, they will be subtracted from the data specifically.
        units : string
            unit of data that needs to be converted (not sr.) assumed to be MJy or Jy as options.
         no neg : bool
             negative intensities are assumed to be zero and set accordingly.
           
        Returns
        -------
        integral : dict
            A dictionary containing an ndarray as the val, and the feature name as the key.
        """                          
        
        # retrieving relevant wavelength range
        feature_start =  np.argmin(abs(self.wavelengths - feature_bounds[0]))
        feature_end = np.argmin(abs(self.wavelengths - feature_bounds[1]))
    
        wavelengths = self.wavelengths[feature_start : feature_end]
        data = np.copy(self.data[feature_start : feature_end])
        
        # determining specific cont to subtract from data
        # if not none and not a specific string, nothing is subtracted
        if cont_sub is None: # XXX make it do no sub
            data -= self.continuum[feature_start : feature_end]
        else:
            # remove potential \n from end because they are annoying if cont_sub is printed
            if '\n' in cont_sub:
                cont_sub = cont_sub[:-1] # \n counts as 1 character
            # subtract conts from data
            if 'mbb' in cont_sub:
                data -= self.mbb_cont[feature_start : feature_end]
            if 'global' in cont_sub:
                data -= self.global_spline_cont[feature_start : feature_end]
            if 'spline' in cont_sub:
                data -= self.spline_cont[feature_start : feature_end]
            if 'local' in cont_sub:
                # note local_cont may have nans on either side of the feature
                data -= self.local_cont[feature_start : feature_end]
                data[np.isnan(data)] = 0
        
        # # calculating max
        # max_data = np.copy(data)
        # if max_bounds is not None:
        #     if max_bounds[0] > wavelengths[0] and max_bounds[1] < wavelengths[-1]:
        #         max_start =  np.argmin(abs(wavelengths - max_bounds[0]))
        #         max_end = np.argmin(abs(wavelengths - max_bounds[1]))
        #         max_data = data[max_start : max_end]
            
        # max_val = pahf.cube_max(max_data)
    
        # changing units 
        si_cube = np.zeros(data.shape)*(u.W/((u.m**2)*u.micron*u.sr))
        if units == 'MJy':
            jy_cube = (data*10**6)*(u.Jy/u.sr)
        elif units == 'Jy':
            jy_cube = (data)*(u.Jy/u.sr)

        si_cube = jy_cube.to(u.W/((u.m**2)*u.micron*u.sr), equivalencies = 
                             u.spectral_density(wavelengths[:, new, new]*u.micron))
        
        # performing numerical integration
        integrand_temp = si_cube.value
        integral = simpson(integrand_temp, x=wavelengths, axis=0)
        
        # interpretation of negative integral
        if no_neg == True and np.any(integral) < 0:
            integral[integral<0] = np.nan
        
        if feature_name is not None: # feature_name will be a string
            # check if feature_integrals dict exists, create it if it doesnt
            if hasattr(self, 'feature_integrals') == True:
                self.feature_integrals[feature_name] = integral
                # self.feature_max[feature_name] = max_val
                self.feature_bounds[feature_name] = feature_bounds
                self.feature_cont_type[feature_name] = cont_sub
            else:
                self.feature_integrals = {feature_name : integral}
                # self.feature_max = {feature_name : max_val}
                self.feature_bounds = {feature_name : feature_bounds}
                self.feature_cont_type = {feature_name : cont_sub}
                
        else:
            return integral
        
        
        
    def calc_pah_properties(self, ev, include_3p4=False):
        integral_33 = self.feature_integrals['3p3']
        if include_3p4 == True:
            integral_33 += self.feature_integrals['3p4']
            
        integral_77 = self.feature_integrals['7p7']
        integral_112 = self.feature_integrals['11p2']
        self.charge, self.size = pahf.calc_pah_properties(integral_33, integral_77, integral_112, ev)


    
    def calc_error(self, feature_wavelength, feature_extent, error_wave):
        """
        calculates the error of assosiated integrals, based on their RMS.

        Parameters
        ----------
        feature_wavelength : float
            main wavelength assosiated with the integrated feature, used for the resolution calculation.
        feature_extent : tuple of floats
            beginning and ending wavelengths to be integrated over.
       error_wave : float
           wavelength to be used for the RMS calculation, assumed to correspond to continuum.
           
        Returns
        -------
        error : numpy.ndarray
            error array corresponding to the intensity with matching units.
        """     
        error_index = np.argmin(abs(self.wavelengths - error_wave))
        
        wavelengths = self.wavelengths[error_index - 25 : error_index + 25]
        data = (self.data - self.continuum)[error_index - 25 : error_index + 25]
        array_y, array_x = self.shape
        
        # changing units 
        si_cube = np.zeros(data.shape)*(u.W/((u.m**2)*u.micron*u.sr))
        jy_cube = (data*10**6)*(u.Jy/u.sr)

        # need to convert units one spectra at a time
        for i, j in ((i, j) for i in range(array_y) for j in range(array_x)):
            si_cube[:,i,j] = jy_cube[:,i,j].to(u.W/((u.m**2)*u.micron*u.sr), equivalencies =\
                                                u.spectral_density(wavelengths*u.micron))

        rms_data = si_cube.value
    
        # calculating RMS, turning into error
        rms = (np.var(rms_data, axis=0))**0.5
        resolution = pahf.calculate_miri_R(feature_wavelength)
        delta_wave = feature_wavelength/resolution
        num_points = (feature_extent[1] - feature_extent[0])/delta_wave
        error = rms*delta_wave*(num_points)**0.5
        
        return error
    

    
    def stitch_data(self, DataCube2, offset=None, no_offset=False, boundary_pupd=False, nirspec_to_miri=False):
        """
        This function takes in 2 adjacent wavelength and image data arrays, presumably 
        from the same part of the image fov (field of view), so they correspond to 
        the same location in the sky. It then finds which indices in the lower wavelength 
        data overlap with the beginning of the higher wavelength data, and combines 
        the 2 data arrays in the middle of this region.
        
        It needs to work with arrays that may have different intervals, so it is split into 2
        to take a longer running but more careful approach if needed.

        Parameters
        ----------
        DataCube2 : DataCube
            instance to be stitched into self DataCube.
        offset : NoneType
            uses specified offset instead of calculating one.
        no_offset : bool
            no offsets applied when True.
        boundary_pupd : bool
            some lines like at ch3b-3c are right at boundary, and if pupd present need to consider less area for overlap.
            use furthest from overlap indices instead of nearest in this case. 
        nirspec_to_miri : bool
            additional considerations when stitching nirspec and miri spectra together.
        """    
        
        wave_a = self.wavelengths
        wave_b = DataCube2.wavelengths
        
        data_a = self.data
        data_b = DataCube2.data
        
        if nirspec_to_miri == True:
            # if stitching nirspec to miri, overlap is 4.9-5.25 micron. Limit nirspec to 5.1
            end_in = np.argmin(abs(wave_a - 5.1000))
            wave_a = wave_a[:end_in]
            data_a = data_a[:end_in]
        
        # find where wavelength overlap begins and ends
        overlap_begin = np.argmin(abs(wave_a - wave_b[0]))
        overlap_end = np.argmin(abs(wave_b - wave_a[-1]))
        
        split_wave = (wave_b[overlap_end] + wave_a[overlap_begin])/2
        lower_ind = np.argmin(abs(wave_a - split_wave))
        upper_ind = np.argmin(abs(wave_b - split_wave))
        
        # verify wavelengths only increase
        while wave_b[upper_ind] <= wave_a[lower_ind]:
            upper_ind += 1
        
        # stitching at lower_ind, upper_ind
        wavelengths = np.hstack((wave_a[:lower_ind], wave_b[upper_ind:]))
        
        # calculating offsets
        if no_offset == True:
            offset = 0
        else:
            if boundary_pupd == True:
                # boundary vals only, meant for starting of wave_b for overlap
                offset_a = np.nanmean(data_a[overlap_begin : overlap_begin + 10], axis=0)
                offset_b = np.nanmean(data_b[:10], axis=0)
            else:
                offset_a = np.nanmean(data_a[overlap_begin:], axis=0)
                offset_b = np.nanmean(data_b[:overlap_end], axis=0)
            
            offset = offset_a - offset_b
    
        # applying offset, stitching at lower_ind, upper_ind
        temp = data_b + offset
        data = np.concatenate((data_a[:lower_ind], temp[upper_ind:]), axis=0)
        
        # also stitch original_data using the same parameters including offset
        original_temp = DataCube2.original_data + offset
        original_data = np.concatenate((self.original_data[:lower_ind], original_temp[upper_ind:]), axis=0)
        
        # lastly stitch errors, no offset but same val
        error_data = np.concatenate((self.error[:lower_ind], DataCube2.error[upper_ind:]), axis=0)
        
        overlap = lower_ind #(lower_index, upper_index)
        
        # add info to DataCube
        self.wavelengths = wavelengths
        self.original_data = original_data
        self.data = data
        self.overlap.append(overlap)
        self.error = error_data
        
        self.offset = offset
        
        

    def generate_random_index(self, N, mask=None):
        """
        generates N random indices to use for plotting, without repeats.

        Parameters
        ----------
        N : int
            How many random indices to calculate. Since repeats are avoided, N should be larger than
            the number of possible indices to prevent infinite loops.
        mask : NoneType
            when an array is specified as a mask, random indices will need to be in the mask region to be counted.
        """    
        
        if mask is None:
            mask = self.fov_mask
            
        random.seed(69420)
        
        rand_y_list = []
        rand_x_list = []
        
        rand_duplicates = {'hello'}
        
        i = 0
        while i < N:
            rand_y = random.randint(0, self.shape[0] - 1)
            rand_x = random.randint(0, self.shape[1] - 1)
            if mask[rand_y, rand_x] != 0:
                temp = f'{rand_y}, {rand_x}'
                if temp not in rand_duplicates:
                    rand_y_list.append(rand_y)
                    rand_x_list.append(rand_x)
                    rand_duplicates.add(temp)
                    i += 1
            
        self.rand_index = [np.array(rand_y_list), np.array(rand_x_list)]
            

    
    def region_to_mask(self, region_file):
        """
        converts region files generated in ds9 to numpy arrays.

        Parameters
        ----------
        region_file : string
            file location of the region file.
           
        Returns
        -------
        regmask : numpy.ndarray
            array corresponding to region. 1 inside, and 0 outside region.
        """     

        region = regions.Regions.read(region_file, format='ds9')
        fits_cube = fits.open(self.fits_file)
        w = wcs.WCS(fits_cube[1].header).dropaxis(2)

        regmask = region[0].to_pixel(w).to_mask(mode='subpixels', subpixels=1).to_image(shape=self.shape)
    
        return regmask
    
    
    
    def regrid(self, N, x_start=0, y_start=0):
        """
        Regrids data cube. Can specify starting indices to ensure for example that a 2x2 central source
        becomes 1 pixel and not a quarter of 4 pixels.

        Parameters
        ----------
        N : int
            size of square to regrid to, ex 2x2.
        x_start : int
            first x index to use in regridding.
        y_start : int
            first y index to use in regridding.
        """     
        data = self.data
        original_data = self.original_data
        error = self.error
        
        #defining current size with trimmed beginning if specified
        size_y = len(data[0,:,0]) 
        size_x = len(data[0,0,:]) 
        
        reduced_size_y = size_y - y_start
        reduced_size_x = size_x - x_start
        
        #Figure out if any indices need to be discarded, so that the current size will
        #be divisible by N
        remainder_y = (reduced_size_y) % N
        remainder_x = (reduced_size_x) % N
        
        if remainder_y != 0:
            size_y = size_y - remainder_y
            
        if remainder_x != 0:
            size_x = size_x - remainder_x
    
        #building new arrays
        size_wavelength = int(len(data[:,0,0]))
        rebinned_size_y = int(reduced_size_y/N)
        rebinned_size_x =  int(reduced_size_x/N)
        rebinned_data = np.zeros((size_wavelength, rebinned_size_y, rebinned_size_x))
        rebinned_original_data = np.zeros((size_wavelength, rebinned_size_y, rebinned_size_x))
        rebinned_error = np.zeros((size_wavelength, rebinned_size_y, rebinned_size_x))
        
        for y in range(y_start, size_y, N):
            for x in range(x_start, size_x, N):
                #note that y:y+N will have y+1,...,y+N, with length N, so want to subtract 1 from these to include y
                
                #taking mean over the pixels to be put in 1 bin
                temp_data = np.nanmean(data[:, y : y + N, x : x + N], axis=(1,2))
                temp_original_data = np.nanmean(original_data[:, y : y + N, x : x + N], axis=(1,2))
                
                # error propagation over the pixels to be put in 1 bin
                temp_error1 = error**2
                temp_error2 = np.nansum(temp_error1[:, y : y + N, x : x + N], axis=(1,2))
                temp_error = (temp_error2**0.5)/(N**2)
                
                #adding new pixel to array. y/N and x/N should always be integers, because the remainder was removed above.
                rebinned_data[:, int((y - y_start)/N), int((x - x_start)/N)] = temp_data
                rebinned_original_data[:, int((y - y_start)/N), int((x - x_start)/N)] = temp_original_data
                rebinned_error[:, int((y - y_start)/N), int((x - x_start)/N)] = temp_error
        
        # replacing data and sizes
        self.data = rebinned_data
        self.original_data = rebinned_original_data
        self.error = rebinned_error
        self.shape = ([rebinned_size_y, rebinned_size_x])
        
        # replace rand_index if it exists
        try:
            rand_y, rand_x = self.rand_index
            rebinned_rand_y = (rand_y - y_start)//N
            rebinned_rand_x = (rand_x - x_start)//N
            self.rand_index = [rebinned_rand_y, rebinned_rand_x]
            
        except:
           print('oops') # pass
       
        
       
    def make_template(self, template_loc):
        
        # intended to be used immediately after stitching, and no later. 
        
        # assume for now that template_loc is a collection of indices
        
        # making a new DataCube instance to store the template data
        TemplateCube = copy.deepcopy(self)
        
        # updating shape
        TemplateCube.shape = np.array([1, 1])
        
        # defining for convinience
        data = TemplateCube.data
        original_data = TemplateCube.original_data
        y = template_loc[:, 0]
        x = template_loc[:, 1]
        
        # calculating mean over indices
        N = len(y)
        
        template_data = data[:, y[0], x[0]]
        template_original_data = original_data[:, y[0], x[0]]
        i = 1
        while i < N:
            template_data += data[:, y[i], x[i]]
            template_original_data += original_data[:, y[i], x[i]]
            i += 1
            
        template_data = template_data/N
        template_original_data = template_original_data/N
    
        # making data 3 dimensional for consistency
        template_data = template_data[:, np.newaxis, np.newaxis]
        template_original_data = template_original_data[:, np.newaxis, np.newaxis]
        
        # updating arguments
        TemplateCube.data = template_data
        TemplateCube.original_data = template_original_data
        
        return TemplateCube
    
    
    
    def save(self, file_loc):
        with open(file_loc, 'wb') as file:
            pickle.dump(self.__dict__, file)
            

            
    @staticmethod
    def load(file_loc):
        with open(file_loc, 'rb') as file:
            data = pickle.load(file)
            
        class_inst = DataCube('_', '_', '_', '_', '_', '_', '_', '_', '_', '_') # 10 items
        class_inst.__dict__ = data
        
        return class_inst
    

