import instaloader

def fetch_instagram_profile_data(username):
    L = instaloader.Instaloader()
    profile = instaloader.Profile.from_username(L.context, username)

    return {
        'profile pic': int(profile.profile_pic_url is not None),
        'private': int(profile.is_private),
        '#posts': profile.mediacount,
        '#followers': profile.followers,
        '#follows': profile.followees,
        'bio': profile.biography,
        'profile_pic_url': profile.profile_pic_url
    }
