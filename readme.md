# Image Recognition

## Overview

### Usage
This program will operate a webcam or other targeted camera to detect faces in view. 
Any faces will have a bounding box around them with the user's identified name and confidence score listed above.

In the case of an unknown user, the label will read None with the confidence of its closest match. 
In the case where its closest score is under 80% or as otherwise defined in .env as MATCH_THRESHOLD, 
the label will continue to read None.

If a user tries to perform a face capture with an unknown user in frame, 
a GUI will pop up with an image of the detected user prompting for a name. 
If one is provided, the capture will be saved under that user. 
If this user already exists, it will be added to their training set. 
Otherwise, a new folder for this user will be created.

### Input Keys
The user may operate this application with the following key actions:

* C: Capture the image of the first detected face in view.
>As explained above, if the face is not recognized, a GUI will pop up prompting for the user to be identified.
* Z: Deletes the most recent capture.
>This maintains a stack of all unenrolled captures in the session and will operate on a FILO (First In Last Out) basis. 
> When the stack is empty, any attempts to remove an image will alert the user that there are no more unenrolled images to remove.
* E: Enrolls all captured images to the training set. 
 >This will update the local training data with all new captures in the capture stack. 
> When this is run, the capture stack will be cleared and all newly enrolled files cannot be deleted using the Z key. 
 > Enrollment takes place at the start of a sesssion and operates on session memory, 
 > so if you wish to remove any enrolled images from training, they can be deleted from their directory 
 > safely between running sessions.
 
### Why did I make this?
The goal of the project is to develop further hands-on work with computer vision models, image detection, recognition, 
and adaptive training. This will act as a foundation for more advanced work and is meant to keep my knowledge current