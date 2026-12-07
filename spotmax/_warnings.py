import os

from . import html_func, utils, ACDC_PACKAGE_LAYOUT

def warn_background_value_is_zero(logger_func, logger_warning_report=None):
    text = (
        'Background value is 0 --> '
        'spot center intensity to background ratio is infinite'
    )
    print('')
    logger_func(f'[WARNING]: {text}')
    
    if logger_warning_report is None:
        return
    
    logger_warning_report(text)

def warnSelectOnlyOneSpotItemsToolbutton(numButtons: int, qparent=None):
    if ACDC_PACKAGE_LAYOUT:
        from cellacdc.shared.widgets import message_box as acdc_widgets_message_box
    else:
        # Cell-ACDC <= 1.9.0
        from cellacdc import widgets as acdc_widgets_message_box
    
    txt = html_func.paragraph(f"""
        You have <b>{numButtons} spot annotation sets selected</b> (see vertical toolbar on the left).<br><br>

        While you can load and visualise results from <b>multiple previous analyses</b> simultaneously,<br>
        you can <b>edit only one annotation set at a time</b>.<br><br>
        
        To enable editing, select exactly one annotation set using the <b>toolbutton in the vertical toolbar on the left</b>,<br>
        identified by the same icon used for the spot markers.<br><br>
        
        The selected annotation set will be the <b>only one you can edit</b>.<br><br>

        Thank you for your patience!
    """)
    
    msg = acdc_widgets_message_box.myMessageBox(wrapText=False)
    msg.warning(
        qparent, 'Select only one spot annotation set', txt, 
    )

def warnSpotmaxOutFolderDoesNotExist(spotmax_out_path, qparent=None):
    if ACDC_PACKAGE_LAYOUT:
        from cellacdc.shared.widgets import message_box as acdc_widgets_message_box
    else:
        # Cell-ACDC <= 1.9.0
        from cellacdc import widgets as acdc_widgets_message_box
    
    txt = html_func.paragraph(f"""
        The <code>spotMAX_output</code> folder below <b>does not 
        exist</b>.<br><br>
        SpotMAX results cannot be loaded.
    """)
    
    msg = acdc_widgets_message_box.myMessageBox(wrapText=False)
    msg.warning(
        qparent, 'SpotMAX folder not found', txt, 
        commands=(spotmax_out_path,),
        path_to_browse=os.path.dirname(spotmax_out_path)
    )

def warnSpotsDetectedOutsideCells(segm_endname, qparent=None):
    if ACDC_PACKAGE_LAYOUT:
        from cellacdc.shared.widgets import message_box as acdc_widgets_message_box
    else:
        # Cell-ACDC <= 1.9.0
        from cellacdc import widgets as acdc_widgets_message_box
    
    txt = html_func.paragraph(f"""
        WARNING: Some spots were detected <b>outside of the segmented 
        objects</b> (see segm. file `{segm_endname}`).<br><br>
        To make sure these spots are detected deactivate the 
        following parameter:<br><br>
        <code>Skip objects where segmentation failed = False</code> 
    """)
    
    msg = acdc_widgets_message_box.myMessageBox(wrapText=False)
    msg.warning(qparent, 'Spots detected outside objects', txt)

def warnNeuralNetNotInitialized(qparent=None, model_type='SpotMAX AI'):
    if ACDC_PACKAGE_LAYOUT:
        from cellacdc.shared.widgets import message_box as acdc_widgets_message_box
    else:
        # Cell-ACDC <= 1.9.0
        from cellacdc import widgets as acdc_widgets_message_box
    
    txt = html_func.paragraph(f"""
        {model_type} <b>parameters</b> were <b>not initialized</b>.<br><br>
        
        You need to <b>initialize the model's parameters</b> by clicking on the settings 
        button on the right of the selection box<br>
        at the <code>Spots segmentation method</code> parameter.
    """)
    
    msg = acdc_widgets_message_box.myMessageBox(wrapText=False)
    msg.warning(qparent, 'Model parameters not initialized', txt)

def log_files_in_folder(folderpath: os.PathLike, logger_func=print):
    files = utils.listdir(folderpath)
    files_str = '\n'.join([f'* {file}' for file in files])
    head_sep = '-'*100
    foot_sep = '='*100
    logger_func(
        f'{head_sep}\n'
        f'Files found in the folder "{folderpath}":\n\n'
        f'{files_str}\n'
        f'{foot_sep}\n'
    )