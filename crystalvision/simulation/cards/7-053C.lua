-- Zu (7-053C): Put Zu into the Break Zone: Activate all the Backups you
-- control.
-- Discard Zu: Choose up to 2 Backups you control. Activate them. You can only
-- use this ability if Zu is in your hand.
-- BLOCKED (not scripted): "Discard Zu: ... You can only use this ability if Zu
-- is in your hand." (needs activated abilities usable from the hand)
return {
    activated = {
        discard_source = true,
        on_resolve = function(ctx) ctx:activate_backups() end,
    },
}
