-- Golbez: when put into the Break Zone, may play up to four cost-2 Forwards
-- with different Elements; their auto-abilities do not trigger.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        if ctx:may() then
            ctx:search_play_forwards_distinct_elements(2, 4)
        end
    end,
}
