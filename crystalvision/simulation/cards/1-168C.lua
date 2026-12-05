-- Geomancer (Water): when it is put from the field into the Break Zone,
-- draw 1 card.
return {
    on_leave_field = function(ctx)
        ctx:draw(1)
    end,
}
