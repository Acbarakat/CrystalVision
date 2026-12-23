-- Horror of Antiquity (3-075C): When Horror of Antiquity is put from the
-- field into the Break Zone, you may play 1 [Card Name (Horror of
-- Antiquity)] from your hand onto the field.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        ctx:play_from_hand_spec({ name = "Horror of Antiquity", optional = true })
    end,
}
