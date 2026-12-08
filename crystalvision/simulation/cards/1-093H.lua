-- Vanille (Earth, 1-093H): When Vanille is put from the field into the Break
-- Zone, search for 1 [Card Name (Hecatoncheir)] and remove it from the game.
-- If you do so, return Vanille onto the field dull.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then
            return
        end
        if ctx:search_remove_card_name("Hecatoncheir") then
            ctx:return_source_to_field(true)
        end
    end,
}
