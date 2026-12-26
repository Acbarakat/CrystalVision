-- Ranperre (10-104R): When Ranperre is put from the field into the Break Zone,
-- you may play 1 [Category (XI)] Forward from your hand onto the field.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        ctx:play_from_hand_spec({ kind = "Forward", category = "XI", optional = true })
    end,
}
