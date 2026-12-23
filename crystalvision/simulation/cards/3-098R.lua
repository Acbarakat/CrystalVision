-- Angeal (3-098R): When Angeal is put from the field into the Break Zone,
-- you may search for 1 [Card Name (Zack)] and add it to your hand.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        if ctx:may() then ctx:search_card_name("Zack") end
    end,
}
