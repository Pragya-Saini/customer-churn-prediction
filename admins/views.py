from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from users.models import UserRegistrationModel


# Create your views here.

def AdminLoginCheck(request):
    if request.method == 'POST':
        usrid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("User ID is = ", usrid)
        if usrid == 'admin' and pswd == 'admin':
            return render(request, 'admins/AdminHome.html')
        elif usrid == 'Admin' and pswd == 'Admin':
            return render(request, 'admins/AdminHome.html')
        else:
            messages.success(request, 'Please Check Your Login Details')
    return render(request, 'AdminLogin.html', {})


def ViewRegisteredUsers(request):
    data = UserRegistrationModel.objects.all()
    return render(request, 'admins/RegisteredUsers.html', {'data': data})


def AdminActivateUser(request, uid):
    user = get_object_or_404(UserRegistrationModel, id=uid)
    user.status = 'activated'
    user.save()
    return redirect('ViewRegisteredUsers')



# Delete User
def AdminDeleteUser(request, uid):
    user = get_object_or_404(UserRegistrationModel, id=uid)
    user.delete()
    return redirect('ViewRegisteredUsers')



def AdminHome(request):
    return render(request, 'admins/AdminHome.html')