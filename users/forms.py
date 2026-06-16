from django import forms
from .models import UserRegistrationModel

class UserRegistrationForm(forms.ModelForm):

    name = forms.CharField(
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter full name',
            'pattern': '[a-zA-Z ]+'
        }),
        required=True
    )

    loginid = forms.CharField(
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Create login ID',
            'pattern': '[a-zA-Z]+'
        }),
        required=True
    )

    email = forms.EmailField(
        widget=forms.EmailInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter email address'
        }),
        required=True
    )

    mobile = forms.CharField(
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter 10-digit mobile number',
            'pattern': '[6-9][0-9]{9}'
        }),
        required=True
    )

    password = forms.CharField(
        widget=forms.PasswordInput(attrs={
            'class': 'form-control',
            'placeholder': 'Create strong password'
        }),
        required=True
    )

    class Meta:
        model = UserRegistrationModel
        fields = ['name', 'loginid', 'email', 'mobile', 'password']
